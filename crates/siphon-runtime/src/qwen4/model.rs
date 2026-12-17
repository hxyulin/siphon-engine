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

pub use crate::qwen4::mtp_adaptive::{DEFAULT_QWEN4_DRAFT, MAX_QWEN4_DRAFT, MtpAdaptiveStats};
pub use crate::qwen4::prompt_lookup::PromptLookupStats;
use crate::qwen4::prompt_lookup::{MAX_QWEN4_LOOKUP_DRAFT, PromptLookup};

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

/// Storage format and residency for Qwen 4 QSA key/value caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4KvMode {
    /// Unquantized BF16 K/V caches in GPU VRAM (`20.0 KiB/tok` across 10 QSA layers).
    #[default]
    Bf16,
    /// Per-32-element group FP8-E4M3 K/V caches in GPU VRAM (`10.625 KiB/tok` across 10 layers).
    Fp8,
    /// Per-32-element group FP8-E4M3 K/V caches in page-locked, device-mapped host RAM
    /// (`0` GPU VRAM for K/V; only the compressed indexer cache stays on GPU at `0.625 KiB/tok`).
    /// Because QSA sparse attention attends only to 2,048 selected tokens/layer, decode reads
    /// ~21 MiB over PCIe 4.0 even at 512K context.
    Fp8Host,
    /// Per-32-element group NVFP4 (4-bit E2M1) K/V caches in page-locked, device-mapped host RAM
    /// (`0` GPU VRAM for K/V; `5.625 KiB/tok` host RAM vs `10.625 KiB/tok` for FP8 — cutting both
    /// host RAM and PCIe transfer traffic nearly in half on Gen4 x16 GPUs such as RTX 4090).
    Nvfp4Host,
}

impl Qwen4KvMode {
    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Fp8Host => "fp8-host",
            Self::Nvfp4Host => "nvfp4-host",
        }
    }

    /// GPU VRAM bytes consumed per sequence position per QSA layer (including BF16 compressed indexer keys).
    #[must_use]
    pub const fn vram_bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        self.vram_bytes_per_pos_per_layer_with_indexer(cfg, Qwen4IndexerMode::Bf16)
    }

    /// GPU VRAM bytes consumed per sequence position per QSA layer for a specific [`Qwen4IndexerMode`].
    #[must_use]
    pub const fn vram_bytes_per_pos_per_layer_with_indexer(
        self,
        cfg: &Qwen4Config,
        indexer_mode: Qwen4IndexerMode,
    ) -> usize {
        let idx = indexer_mode.bytes_per_pos_per_layer(cfg);
        let kv = match self {
            Self::Bf16 => 2 * cfg.num_key_value_heads * cfg.head_dim * 2,
            Self::Fp8 => 2 * cfg.num_key_value_heads * (cfg.head_dim + (cfg.head_dim / 32) * 2),
            Self::Fp8Host | Self::Nvfp4Host => 0,
        };
        kv + idx
    }

    /// Pinned host RAM bytes consumed per sequence position per QSA layer.
    #[must_use]
    pub const fn host_bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        match self {
            Self::Bf16 | Self::Fp8 => 0,
            Self::Fp8Host => 2 * cfg.num_key_value_heads * (cfg.head_dim + (cfg.head_dim / 32) * 2),
            Self::Nvfp4Host => {
                2 * cfg.num_key_value_heads * (cfg.head_dim / 2 + (cfg.head_dim / 32) * 2)
            }
        }
    }
}

/// Shared CUDA VMM page pools backing dynamically mapped Qwen 4 KV caches and compressed
/// indexer keys across concurrent slots.
#[derive(Debug, Clone)]
pub struct Qwen4KvPools {
    /// Device VRAM page pool backing `k_comp_cache` (and GPU-resident KV for `bf16` / `fp8`).
    pub gpu: PagePool,
    /// Optional host-pinned VMM page pool backing `fp8-host` / `nvfp4-host` KV caches.
    pub host: Option<PagePool>,
}

/// Device, UVA host-mapped, or VMM-pooled buffer exposing a fixed [`CudaSlice`] view.
#[derive(Debug)]
enum KvBuf<T> {
    Device(CudaSlice<T>),
    Host(HostMapped<T>),
    Pooled {
        view: ManuallyDrop<CudaSlice<T>>,
        pooled: Pooled,
    },
}

impl<T> KvBuf<T> {
    fn alloc_device(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self>
    where
        T: DeviceRepr + ValidAsZeroBits,
    {
        Ok(Self::Device(stream.alloc_zeros::<T>(len)?))
    }

    fn alloc_host(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self>
    where
        T: DeviceRepr + ValidAsZeroBits + Copy,
    {
        Ok(Self::Host(HostMapped::alloc_zeros(stream, len)?))
    }

    fn reserve_pooled(
        stream: &Arc<CudaStream>,
        pool: &PagePool,
        len: usize,
    ) -> anyhow::Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .context("pooled KV buffer byte size overflow")?;
        let pooled = Pooled::reserve(pool, bytes)?;
        // SAFETY: `pooled.ptr()` starts a fixed VMM reservation of at least `bytes` that lives
        // for the lifetime of `KvBuf::Pooled`. `ManuallyDrop` ensures `cudarc` never calls
        // `cuMemFree` on it; callers map pages up to the active position before launching kernels.
        let view = unsafe { stream.upgrade_device_ptr::<T>(pooled.ptr(), len) };
        Ok(Self::Pooled {
            view: ManuallyDrop::new(view),
            pooled,
        })
    }

    fn pages_to(&self, elem_count: usize) -> usize {
        match self {
            Self::Pooled { pooled, .. } => {
                pooled.pages_to(elem_count.saturating_mul(std::mem::size_of::<T>()))
            }
            Self::Device(_) | Self::Host(_) => 0,
        }
    }

    fn ensure_mapped(
        &mut self,
        elem_count: usize,
        zero: bool,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        if let Self::Pooled { pooled, .. } = self {
            let bytes = elem_count.saturating_mul(std::mem::size_of::<T>());
            if zero {
                pooled.map_to(bytes, stream)?;
            } else {
                let _ = pooled.map_to_uninit(bytes)?;
            }
        }
        Ok(())
    }

    fn mapped_pages(&self) -> usize {
        match self {
            Self::Pooled { pooled, .. } => pooled.pages().len(),
            Self::Device(_) | Self::Host(_) => 0,
        }
    }

    fn unmap_all(&mut self) -> anyhow::Result<()> {
        if let Self::Pooled { pooled, .. } = self {
            pooled.unmap_from(0)?;
        }
        Ok(())
    }
}

impl<T> Deref for KvBuf<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Device(s) => s,
            Self::Host(h) => h.slice(),
            Self::Pooled { view, .. } => view,
        }
    }
}

impl<T> DerefMut for KvBuf<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Device(s) => s,
            Self::Host(h) => h.slice_mut(),
            Self::Pooled { view, .. } => view,
        }
    }
}

#[derive(Debug)]
enum QsaKvCache {
    Bf16 {
        k: KvBuf<bf16>,
        v: KvBuf<bf16>,
    },
    Fp8Gpu {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
    Fp8Host {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
    Nvfp4Host {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
}

impl QsaKvCache {
    fn alloc(
        stream: &Arc<CudaStream>,
        capacity: usize,
        cfg: &Qwen4Config,
        mode: Qwen4KvMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match mode {
            Qwen4KvMode::Bf16 => {
                if let Some(p) = pools {
                    Ok(Self::Bf16 {
                        k: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        v: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                    })
                } else {
                    Ok(Self::Bf16 {
                        k: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        v: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                    })
                }
            }
            Qwen4KvMode::Fp8 => {
                if let Some(p) = pools {
                    Ok(Self::Fp8Gpu {
                        k_q: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        k_s: KvBuf::reserve_pooled(stream, &p.gpu, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        v_s: KvBuf::reserve_pooled(stream, &p.gpu, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Fp8Gpu {
                        k_q: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        k_s: KvBuf::alloc_device(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        v_s: KvBuf::alloc_device(stream, capacity * scale_dim)?,
                    })
                }
            }
            Qwen4KvMode::Fp8Host => {
                if let Some(hp) = pools.and_then(|p| p.host.as_ref()) {
                    Ok(Self::Fp8Host {
                        k_q: KvBuf::reserve_pooled(stream, hp, capacity * kv_dim)?,
                        k_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, hp, capacity * kv_dim)?,
                        v_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Fp8Host {
                        k_q: KvBuf::alloc_host(stream, capacity * kv_dim)?,
                        k_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_host(stream, capacity * kv_dim)?,
                        v_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                    })
                }
            }
            Qwen4KvMode::Nvfp4Host => {
                if let Some(hp) = pools.and_then(|p| p.host.as_ref()) {
                    Ok(Self::Nvfp4Host {
                        k_q: KvBuf::reserve_pooled(stream, hp, capacity * (kv_dim / 2))?,
                        k_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, hp, capacity * (kv_dim / 2))?,
                        v_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Nvfp4Host {
                        k_q: KvBuf::alloc_host(stream, capacity * (kv_dim / 2))?,
                        k_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_host(stream, capacity * (kv_dim / 2))?,
                        v_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                    })
                }
            }
        }
    }

    fn append_regions(
        &self,
        stream: &CudaStream,
        positions: usize,
        cfg: &Qwen4Config,
        out: &mut Vec<(u64, usize)>,
    ) {
        if positions == 0 {
            return;
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                let bytes = positions * kv_dim * std::mem::size_of::<bf16>();
                out.push((k.device_ptr(stream).0, bytes));
                out.push((v.device_ptr(stream).0, bytes));
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } | Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                let q_bytes = positions * kv_dim;
                let s_bytes = positions * scale_dim * std::mem::size_of::<bf16>();
                out.push((k_q.device_ptr(stream).0, q_bytes));
                out.push((k_s.device_ptr(stream).0, s_bytes));
                out.push((v_q.device_ptr(stream).0, q_bytes));
                out.push((v_s.device_ptr(stream).0, s_bytes));
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                let q_bytes = positions * (kv_dim / 2);
                let s_bytes = positions * scale_dim * std::mem::size_of::<bf16>();
                out.push((k_q.device_ptr(stream).0, q_bytes));
                out.push((k_s.device_ptr(stream).0, s_bytes));
                out.push((v_q.device_ptr(stream).0, q_bytes));
                out.push((v_s.device_ptr(stream).0, s_bytes));
            }
        }
    }

    fn needed_pages(&self, positions: usize, cfg: &Qwen4Config) -> (usize, usize) {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => (
                k.pages_to(positions * kv_dim) + v.pages_to(positions * kv_dim),
                0,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => (
                k_q.pages_to(positions * kv_dim)
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * kv_dim)
                    + v_s.pages_to(positions * scale_dim),
                0,
            ),
            Self::Fp8Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.pages_to(positions * kv_dim)
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * kv_dim)
                    + v_s.pages_to(positions * scale_dim),
            ),
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.pages_to(positions * (kv_dim / 2))
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * (kv_dim / 2))
                    + v_s.pages_to(positions * scale_dim),
            ),
        }
    }

    fn ensure_mapped(
        &mut self,
        positions: usize,
        cfg: &Qwen4Config,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                k.ensure_mapped(positions * kv_dim, true, stream)?;
                v.ensure_mapped(positions * kv_dim, true, stream)?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * kv_dim, true, stream)?;
                k_s.ensure_mapped(positions * scale_dim, true, stream)?;
                v_q.ensure_mapped(positions * kv_dim, true, stream)?;
                v_s.ensure_mapped(positions * scale_dim, true, stream)?;
            }
            Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * kv_dim, false, stream)?;
                k_s.ensure_mapped(positions * scale_dim, false, stream)?;
                v_q.ensure_mapped(positions * kv_dim, false, stream)?;
                v_s.ensure_mapped(positions * scale_dim, false, stream)?;
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * (kv_dim / 2), false, stream)?;
                k_s.ensure_mapped(positions * scale_dim, false, stream)?;
                v_q.ensure_mapped(positions * (kv_dim / 2), false, stream)?;
                v_s.ensure_mapped(positions * scale_dim, false, stream)?;
            }
        }
        Ok(())
    }

    fn mapped_pages(&self) -> (usize, usize) {
        match self {
            Self::Bf16 { k, v } => (k.mapped_pages() + v.mapped_pages(), 0),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => (
                k_q.mapped_pages() + k_s.mapped_pages() + v_q.mapped_pages() + v_s.mapped_pages(),
                0,
            ),
            Self::Fp8Host { k_q, k_s, v_q, v_s } | Self::Nvfp4Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.mapped_pages() + k_s.mapped_pages() + v_q.mapped_pages() + v_s.mapped_pages(),
            ),
        }
    }

    fn unmap_all(&mut self) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => {
                k.unmap_all()?;
                v.unmap_all()?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s }
            | Self::Fp8Host { k_q, k_s, v_q, v_s }
            | Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                k_q.unmap_all()?;
                k_s.unmap_all()?;
                v_q.unmap_all()?;
                v_s.unmap_all()?;
            }
        }
        Ok(())
    }

    fn copy_slot(
        &mut self,
        stream: &Arc<CudaStream>,
        src_pos: usize,
        dst_pos: usize,
        cfg: &Qwen4Config,
    ) -> anyhow::Result<()> {
        if src_pos == dst_pos {
            return Ok(());
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                let (k_src, k_dst) = (
                    src_pos * kv_dim..(src_pos + 1) * kv_dim,
                    dst_pos * kv_dim..(dst_pos + 1) * kv_dim,
                );
                let mut tmp = stream.alloc_zeros::<bf16>(kv_dim)?;
                stream.memcpy_dtod(&k.slice(k_src.clone()), &mut tmp)?;
                stream.memcpy_dtod(&tmp, &mut k.slice_mut(k_dst.clone()))?;
                stream.memcpy_dtod(&v.slice(k_src), &mut tmp)?;
                stream.memcpy_dtod(&tmp, &mut v.slice_mut(k_dst))?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                // `src_pos != dst_pos` guarantees non-overlapping slices!
                let src_kv = src_pos * kv_dim..(src_pos + 1) * kv_dim;
                let dst_kv = dst_pos * kv_dim..(dst_pos + 1) * kv_dim;
                let src_sc = src_pos * scale_dim..(src_pos + 1) * scale_dim;
                let dst_sc = dst_pos * scale_dim..(dst_pos + 1) * scale_dim;
                if src_pos < dst_pos {
                    let (a, mut b) = k_q.split_at_mut(dst_kv.start);
                    stream.memcpy_dtod(&a.slice(src_kv.clone()), &mut b.slice_mut(..kv_dim))?;
                    let (sa, mut sb) = k_s.split_at_mut(dst_sc.start);
                    stream
                        .memcpy_dtod(&sa.slice(src_sc.clone()), &mut sb.slice_mut(..scale_dim))?;
                    let (va, mut vb) = v_q.split_at_mut(dst_kv.start);
                    stream.memcpy_dtod(&va.slice(src_kv), &mut vb.slice_mut(..kv_dim))?;
                    let (vsa, mut vsb) = v_s.split_at_mut(dst_sc.start);
                    stream.memcpy_dtod(&vsa.slice(src_sc), &mut vsb.slice_mut(..scale_dim))?;
                } else {
                    let (mut a, b) = k_q.split_at_mut(src_kv.start);
                    stream.memcpy_dtod(&b.slice(..kv_dim), &mut a.slice_mut(dst_kv.clone()))?;
                    let (mut sa, sb) = k_s.split_at_mut(src_sc.start);
                    stream
                        .memcpy_dtod(&sb.slice(..scale_dim), &mut sa.slice_mut(dst_sc.clone()))?;
                    let (mut va, vb) = v_q.split_at_mut(src_kv.start);
                    stream.memcpy_dtod(&vb.slice(..kv_dim), &mut va.slice_mut(dst_kv))?;
                    let (mut vsa, vsb) = v_s.split_at_mut(src_sc.start);
                    stream.memcpy_dtod(&vsb.slice(..scale_dim), &mut vsa.slice_mut(dst_sc))?;
                }
            }
            Self::Fp8Host { .. } | Self::Nvfp4Host { .. } => {
                anyhow::bail!("tree leaf copy_slot is only supported for GPU KV caches");
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16, FP8, or NVFP4 QSA KV preparation uniformly"
    )]
    fn prep_kv(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.prep_kv_mrope(
            ops,
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16, FP8, or NVFP4 QSA KV preparation with optional 3D M-RoPE"
    )]
    fn prep_kv_mrope(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => ops.qsa_prep_kv_mrope(
                stream,
                q_proj_out,
                k_proj_out,
                v_proj_out,
                q_norm_w,
                k_norm_w,
                q_out,
                gate_out,
                k,
                v,
                start_pos_ptr,
                branch_parent_ptr,
                mrope,
                rows,
                num_q_heads,
                num_kv_heads,
                eps,
                rope_theta,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } | Self::Fp8Host { k_q, k_s, v_q, v_s } => ops
                .qsa_prep_kv_fp8_mrope(
                    stream,
                    q_proj_out,
                    k_proj_out,
                    v_proj_out,
                    q_norm_w,
                    k_norm_w,
                    q_out,
                    gate_out,
                    k_q,
                    k_s,
                    v_q,
                    v_s,
                    start_pos_ptr,
                    branch_parent_ptr,
                    mrope,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    eps,
                    rope_theta,
                ),
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => ops.qsa_prep_kv_nvfp4_mrope(
                stream,
                q_proj_out,
                k_proj_out,
                v_proj_out,
                q_norm_w,
                k_norm_w,
                q_out,
                gate_out,
                k_q,
                k_s,
                v_q,
                v_s,
                start_pos_ptr,
                branch_parent_ptr,
                mrope,
                rows,
                num_q_heads,
                num_kv_heads,
                eps,
                rope_theta,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches BF16, dense/sparse FP8 GPU, and staged host-mapped QSA attention uniformly"
    )]
    fn attention(
        &self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        selected_groups: &CudaSlice<i32>,
        host_stage: Option<&mut QsaHostStage>,
        split_scratch: Option<&mut QsaSplitScratch>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => ops.qsa_attention(
                stream,
                q,
                gate,
                k,
                v,
                selected_groups,
                attn_out,
                start_pos_ptr,
                rows,
                num_q_heads,
                num_kv_heads,
                group_budget,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                if let Some(split) = split_scratch
                    && rows <= split.max_rows()
                    && num_q_heads == num_kv_heads * 8
                {
                    ops.qsa_attention_fp8_split(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        split,
                        attn_out,
                        start_pos_ptr,
                        branch_parent_ptr,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                } else if dense_chunk && rows >= 128 && num_q_heads == num_kv_heads * 8 {
                    ops.qsa_attention_fp8_dense(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        attn_out,
                        start_pos_ptr,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                    )
                } else {
                    ops.qsa_attention_fp8(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                }
            }
            Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                if let Some(stage) = host_stage {
                    ops.qsa_attention_fp8_host_staged(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        stage,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                        dense_chunk,
                    )
                } else {
                    ops.qsa_attention_fp8(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                }
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                let stage = host_stage
                    .context("QsaHostStage is required for NVFP4 host-mapped KV caches")?;
                ops.qsa_attention_nvfp4_host_staged(
                    stream,
                    q,
                    gate,
                    k_q,
                    k_s,
                    v_q,
                    v_s,
                    selected_groups,
                    stage,
                    attn_out,
                    start_pos_ptr,
                    start_pos_hint,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    group_budget,
                    dense_chunk,
                )
            }
        }
    }
}

/// Storage precision for Gated DeltaNet recurrent state matrices (`[num_v_heads, 128, 128]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4GdnStateMode {
    /// Full FP32 recurrent state (60 MiB/stream across 30 GDN layers).
    F32,
    /// IEEE FP16 recurrent state (30 MiB/stream; 10-bit mantissa, updated in FP32 registers).
    #[default]
    Fp16,
    /// BF16 recurrent state (30 MiB/stream; 7-bit mantissa, F32 exponent range, updated in FP32).
    Bf16,
    /// Dynamic per-v-column E4M3 FP8 recurrent state (~15.5 MiB/stream; 2x lower VRAM & DRAM traffic).
    Fp8,
}

impl Qwen4GdnStateMode {
    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    const fn kernel_fmt(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::Fp16 => 1,
            Self::Bf16 => 2,
            Self::Fp8 => 3,
        }
    }
}

#[derive(Debug)]
enum GdnRecurrentBuf {
    F32(CudaSlice<f32>),
    U16 { buf: CudaSlice<u16>, is_bf16: bool },
    Fp8(CudaSlice<u8>),
}

impl GdnRecurrentBuf {
    fn alloc(
        stream: &Arc<CudaStream>,
        elems: usize,
        mode: Qwen4GdnStateMode,
    ) -> anyhow::Result<Self> {
        match mode {
            Qwen4GdnStateMode::F32 => Ok(Self::F32(stream.alloc_zeros::<f32>(elems)?)),
            Qwen4GdnStateMode::Fp16 => Ok(Self::U16 {
                buf: stream.alloc_zeros::<u16>(elems)?,
                is_bf16: false,
            }),
            Qwen4GdnStateMode::Bf16 => Ok(Self::U16 {
                buf: stream.alloc_zeros::<u16>(elems)?,
                is_bf16: true,
            }),
            Qwen4GdnStateMode::Fp8 => {
                // `128x128` E4M3 data + `128` FP32 per-v-column scales = `16,896` B/head.
                let bytes = elems + (elems / 128) * 4;
                Ok(Self::Fp8(stream.alloc_zeros::<u8>(bytes)?))
            }
        }
    }

    fn memset_zeros(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        match self {
            Self::F32(b) => stream.memset_zeros(b)?,
            Self::U16 { buf, .. } => stream.memset_zeros(buf)?,
            Self::Fp8(b) => stream.memset_zeros(b)?,
        }
        Ok(())
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F32(b) => b.len() * std::mem::size_of::<f32>(),
            Self::U16 { buf, .. } => buf.len() * std::mem::size_of::<u16>(),
            Self::Fp8(b) => b.len(),
        }
    }

    fn device_ptr(&self, stream: &Arc<CudaStream>) -> u64 {
        match self {
            Self::F32(b) => b.device_ptr(stream).0,
            Self::U16 { buf, .. } => buf.device_ptr(stream).0,
            Self::Fp8(b) => b.device_ptr(stream).0,
        }
    }

    fn device_ptr_mut(&mut self, stream: &Arc<CudaStream>) -> u64 {
        match self {
            Self::F32(b) => b.device_ptr_mut(stream).0,
            Self::U16 { buf, .. } => buf.device_ptr_mut(stream).0,
            Self::Fp8(b) => b.device_ptr_mut(stream).0,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 GDN recurrence uniformly"
    )]
    fn recurrence(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_recurrence(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_recurrence_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                core_out,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_recurrence_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 Chunk-64 GDN prefill uniformly"
    )]
    fn prefill_chunk64(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_prefill_chunk64(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_prefill_chunk64_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_prefill_chunk64_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 verify-record GDN recurrence uniformly"
    )]
    fn verify_record(
        &self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_recurrence_verify_record(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_recurrence_verify_record_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_recurrence_verify_record_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }
}

#[derive(Debug)]
struct GdnState {
    /// `[3, conv_dim]` BF16 causal depthwise conv1d history.
    conv: CudaSlice<bf16>,
    /// `[num_v_heads, 128, 128]` F32, FP16, or BF16 gated delta rule recurrent state.
    recurrent: GdnRecurrentBuf,
}

/// Storage precision for QSA compressed indexer keys (`k_comp_cache`, 1 group per 4 tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4IndexerMode {
    /// Unquantized BF16 compressed indexer keys (`256 B/group` = `64 B/tok/layer` = `640 B/tok`).
    #[default]
    Bf16,
    /// Per-group FP8-E4M3 compressed indexer keys packed in 8-group (`1,056 B`) superblocks
    /// (`128` E4M3 elements + `1` F32 scale = `132 B/group` = `33 B/tok/layer` = `330 B/tok`,
    /// cutting GPU indexer VRAM ~1.94x and halving `qsa_indexer_score` DRAM traffic).
    Fp8,
}

impl Qwen4IndexerMode {
    /// Packed byte size of one 8-group FP8 indexer superblock (`8 * 128 B` E4M3 + `8 * 4 B` F32).
    pub const FP8_BLOCK_BYTES: usize = 1056;

    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    /// Returns `true` when compressed indexer keys are stored in FP8.
    #[must_use]
    pub const fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8)
    }

    /// Approximate GPU VRAM bytes per sequence position per QSA layer for compressed indexer keys.
    #[must_use]
    pub const fn bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        match self {
            Self::Bf16 => (cfg.indexer_head_dim * 2) / cfg.indexer_compress_ratio,
            Self::Fp8 => (cfg.indexer_head_dim + 4) / cfg.indexer_compress_ratio,
        }
    }
}

#[derive(Debug)]
enum KCompCache {
    Bf16(KvBuf<bf16>),
    /// Packed 8-group superblocks (`1,056 B` per 8 groups).
    Fp8(KvBuf<u8>),
}

impl KCompCache {
    fn alloc(
        stream: &Arc<CudaStream>,
        max_groups: usize,
        idx_dim: usize,
        mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        match mode {
            Qwen4IndexerMode::Bf16 => {
                let elems = max_groups.max(1) * idx_dim;
                let buf = if let Some(p) = pools {
                    KvBuf::reserve_pooled(stream, &p.gpu, elems)?
                } else {
                    KvBuf::alloc_device(stream, elems)?
                };
                Ok(Self::Bf16(buf))
            }
            Qwen4IndexerMode::Fp8 => {
                ensure!(
                    idx_dim == 128,
                    "FP8 compressed indexer cache requires indexer_head_dim=128, got {idx_dim}"
                );
                let bytes = max_groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES;
                let buf = if let Some(p) = pools {
                    KvBuf::reserve_pooled(stream, &p.gpu, bytes)?
                } else {
                    KvBuf::alloc_device(stream, bytes)?
                };
                Ok(Self::Fp8(buf))
            }
        }
    }

    const fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8(_))
    }

    fn device_ptr_u64(&self, stream: &CudaStream) -> u64 {
        match self {
            Self::Bf16(b) => b.device_ptr(stream).0,
            Self::Fp8(b) => b.device_ptr(stream).0,
        }
    }

    fn device_ptr_mut_u64(&mut self, stream: &CudaStream) -> u64 {
        match self {
            Self::Bf16(b) => b.device_ptr_mut(stream).0,
            Self::Fp8(b) => b.device_ptr_mut(stream).0,
        }
    }

    fn pages_to(&self, groups: usize, idx_dim: usize) -> usize {
        match self {
            Self::Bf16(b) => b.pages_to(groups.max(1) * idx_dim),
            Self::Fp8(b) => {
                b.pages_to(groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES)
            }
        }
    }

    fn ensure_mapped(
        &mut self,
        groups: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16(b) => b.ensure_mapped(groups.max(1) * idx_dim, true, stream),
            Self::Fp8(b) => b.ensure_mapped(
                groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES,
                true,
                stream,
            ),
        }
    }

    fn append_region(
        &self,
        stream: &CudaStream,
        groups: usize,
        idx_dim: usize,
        out: &mut Vec<(u64, usize)>,
    ) {
        let bytes = match self {
            Self::Bf16(_) => groups * idx_dim * std::mem::size_of::<bf16>(),
            Self::Fp8(_) => groups.div_ceil(8) * Qwen4IndexerMode::FP8_BLOCK_BYTES,
        };
        if bytes > 0 {
            out.push((self.device_ptr_u64(stream), bytes));
        }
    }

    fn mapped_pages(&self) -> usize {
        match self {
            Self::Bf16(b) => b.mapped_pages(),
            Self::Fp8(b) => b.mapped_pages(),
        }
    }

    fn unmap_all(&mut self) -> anyhow::Result<()> {
        match self {
            Self::Bf16(b) => b.unmap_all(),
            Self::Fp8(b) => b.unmap_all(),
        }
    }
}

#[derive(Debug)]
struct QsaState {
    /// Key/value cache storage (BF16 on GPU, FP8-g32 on GPU, or FP8/NVFP4-g32 in host RAM).
    kv: QsaKvCache,
    /// `[4, indexer_head_dim]` BF16 incomplete compression group tail.
    idx_tail: CudaSlice<bf16>,
    /// Compressed indexer keys (`[max_groups, indexer_head_dim]` BF16 or packed 8-group FP8).
    k_comp_cache: KCompCache,
}

impl QsaState {
    fn alloc(
        stream: &Arc<CudaStream>,
        capacity: usize,
        cfg: &Qwen4Config,
        kv_mode: Qwen4KvMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let max_groups = capacity.div_ceil(cfg.indexer_compress_ratio);
        let k_comp_cache = KCompCache::alloc(
            stream,
            max_groups,
            cfg.indexer_head_dim,
            indexer_mode,
            pools,
        )?;
        Ok(Self {
            kv: QsaKvCache::alloc(stream, capacity, cfg, kv_mode, pools)?,
            idx_tail: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
            k_comp_cache,
        })
    }

    fn needed_pages(&self, positions: usize, cfg: &Qwen4Config) -> (usize, usize) {
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        let idx_pages = self.k_comp_cache.pages_to(groups, cfg.indexer_head_dim);
        let (kv_gpu, kv_host) = self.kv.needed_pages(positions, cfg);
        (idx_pages + kv_gpu, kv_host)
    }

    fn ensure_mapped(
        &mut self,
        positions: usize,
        cfg: &Qwen4Config,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        self.k_comp_cache
            .ensure_mapped(groups, cfg.indexer_head_dim, stream)?;
        self.kv.ensure_mapped(positions, cfg, stream)
    }

    fn append_regions(
        &self,
        stream: &CudaStream,
        positions: usize,
        cfg: &Qwen4Config,
        kv_kind: PrefixRegionKind,
        out: &mut Vec<(u64, usize, PrefixRegionKind)>,
    ) {
        out.push((
            self.idx_tail.device_ptr(stream).0,
            self.idx_tail.len() * std::mem::size_of::<bf16>(),
            PrefixRegionKind::Mutable,
        ));
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        let mut comp_tmp = Vec::with_capacity(1);
        self.k_comp_cache
            .append_region(stream, groups, cfg.indexer_head_dim, &mut comp_tmp);
        for (ptr, bytes) in comp_tmp {
            out.push((ptr, bytes, PrefixRegionKind::Mutable));
        }
        let mut kv_tmp = Vec::with_capacity(4);
        self.kv.append_regions(stream, positions, cfg, &mut kv_tmp);
        for (ptr, bytes) in kv_tmp {
            out.push((ptr, bytes, kv_kind));
        }
    }

    fn mapped_pages(&self) -> (usize, usize) {
        let idx_pages = self.k_comp_cache.mapped_pages();
        let (kv_gpu, kv_host) = self.kv.mapped_pages();
        (idx_pages + kv_gpu, kv_host)
    }

    fn unmap_all(&mut self) -> anyhow::Result<()> {
        self.k_comp_cache.unmap_all()?;
        self.kv.unmap_all()
    }
}

#[derive(Debug)]
struct PleState {
    /// `[2]` I64 previous token IDs (initialized to `[eos, eos]`).
    token_hist: CudaSlice<i64>,
    /// `[9, hc_hidden]` BF16 dilated causal conv1d history (`(k=4 - 1) * d=3 = 9`).
    conv: CudaSlice<bf16>,
}

#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "only 40 layer entries exist for the lifetime of the model"
)]
enum LayerState {
    Linear(GdnState),
    Full(QsaState),
}

/// Classification of a prefix-snapshot state region for live-slot zero-copy restore.
/// Append-only KV regions (`FullKv`, `MtpKv`) are skipped on restore when the target slot
/// already holds the exact prefix in its mapped KV buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixRegionKind {
    Mutable,
    FullKv,
    MtpKv,
}

/// Independent sequence state for batched decode slots `1..max_batch` (slot `0` lives directly
/// on [`Qwen4Model`] so single-stream decode incurs zero indirection or extra VRAM).
struct ExtraSlotState {
    layers: Vec<LayerState>,
    ple_states: Vec<Option<PleState>>,
    ple_hist_host: [i64; 2],
    pos: usize,
    rope_delta: i32,
    slot_active: bool,
    live_kv_key: Vec<u32>,
    live_kv_rope_delta: i32,
    live_kv_mtp_pos: usize,
}

impl ExtraSlotState {
    #[expect(
        clippy::too_many_arguments,
        reason = "allocates per-slot GDN, QSA KV, indexer, and PLE state from runtime mode flags"
    )]
    fn alloc(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        weights: &Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
        gdn_state_mode: Qwen4GdnStateMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let conv_dim = cfg.linear_conv_dim();
        let nv = cfg.linear_num_value_heads;
        let hc_h = cfg.hc_hidden_size();
        let eos = i64::from(cfg.primary_eos_id());

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(cfg.num_hidden_layers);
        for lw in &weights.layers {
            let state = match &lw.attn {
                Qwen4AttnWeights::Linear(_) => LayerState::Linear(GdnState {
                    conv: stream.alloc_zeros::<bf16>(3 * conv_dim)?,
                    recurrent: GdnRecurrentBuf::alloc(stream, nv * 128 * 128, gdn_state_mode)?,
                }),
                Qwen4AttnWeights::Full(_) => LayerState::Full(QsaState::alloc(
                    stream,
                    capacity,
                    cfg,
                    kv_mode,
                    indexer_mode,
                    pools,
                )?),
            };
            layers.push(state);
            let ple = if lw.ple.is_some() {
                Some(PleState {
                    token_hist: stream.clone_htod(&[eos, eos])?,
                    conv: stream.alloc_zeros::<bf16>(9 * hc_h)?,
                })
            } else {
                None
            };
            ple_states.push(ple);
        }
        Ok(Self {
            layers,
            ple_states,
            ple_hist_host: [eos, eos],
            pos: 0,
            rope_delta: 0,
            slot_active: false,
            live_kv_key: Vec::new(),
            live_kv_rope_delta: 0,
            live_kv_mtp_pos: 0,
        })
    }
}

enum QsaKvBatchPtrs {
    Bf16 {
        k_ptrs: CudaSlice<u64>,
        v_ptrs: CudaSlice<u64>,
    },
    Quant {
        k_q_ptrs: CudaSlice<u64>,
        k_s_ptrs: CudaSlice<u64>,
        v_q_ptrs: CudaSlice<u64>,
        v_s_ptrs: CudaSlice<u64>,
        nvfp4: bool,
    },
}

struct QsaBatchPtrs {
    kv: QsaKvBatchPtrs,
    idx_tail_ptrs: CudaSlice<u64>,
    k_comp_ptrs: CudaSlice<u64>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "only 40 layer entries exist for the lifetime of the batch runtime"
)]
enum LayerBatchPtrs {
    Linear {
        conv_ptrs: CudaSlice<u64>,
        rec_ptrs: CudaSlice<u64>,
    },
    Full(QsaBatchPtrs),
}

struct BatchPtrTables {
    layers: Vec<LayerBatchPtrs>,
    ple_hist: Vec<Option<CudaSlice<u64>>>,
    ple_conv: Vec<Option<CudaSlice<u64>>>,
}

/// Per-slot bundled MTP state for batched speculative decoding (`slots 1..max_batch`).
struct ExtraMtpSlot {
    state: QsaState,
    idx_tail_post0: CudaSlice<bf16>,
    last_target_hyper: CudaSlice<bf16>,
    pos: usize,
    prompt_lookup: PromptLookup,
}

/// Multi-slot batched speculative verification + batched MTP drafting runtime.
struct BatchSpecRuntime {
    max_draft: usize,
    max_verify_rows: usize,
    extra_mtp: Vec<ExtraMtpSlot>,
    mtp_qsa_ptrs: QsaBatchPtrs,
    mtp_last_hyper_ptrs: CudaSlice<u64>,
    mtp_idx_tail_ptrs: CudaSlice<u64>,
    mtp_idx_tail_post0_ptrs: CudaSlice<u64>,
    commit_stream: Arc<CudaStream>,
    commit_done: CudaEvent,
    commit_pending: bool,
    commit_slot_ids_dev: CudaSlice<i32>,
    commit_base_pos_dev: CudaSlice<i32>,
    commit_token_ids_dev: CudaSlice<u32>,
    gdn_raw_qkv_hist: Vec<CudaSlice<bf16>>,
    gdn_rec_k: Vec<CudaSlice<f32>>,
    gdn_rec_v: Vec<CudaSlice<f32>>,
    gdn_rec_db: Vec<CudaSlice<f32>>,
    gdn_commit_ptrs: CudaSlice<u64>,
    qsa_idx_k_hist: Vec<CudaSlice<bf16>>,
    qsa_commit_ptrs: CudaSlice<u64>,
    ple_x_hist: Option<CudaSlice<bf16>>,
    row_slot_ids_dev: CudaSlice<i32>,
    row_positions_dev: CudaSlice<i32>,
    row_rope_deltas_dev: CudaSlice<i32>,
    row_src_dev: CudaSlice<i32>,
    keep_dev: CudaSlice<i32>,
    row_starts_dev: CudaSlice<i32>,
    row_counts_dev: CudaSlice<i32>,
    root_tokens_dev: CudaSlice<u32>,
    draft_tokens_dev: CudaSlice<u32>,
    draft_tokens_host: PinnedBuf<u32>,
    verify_preds_dev: CudaSlice<u32>,
    verify_preds_host: PinnedBuf<u32>,
    verify_sample_out: CudaSlice<i32>,
    verify_sample_host: PinnedBuf<i32>,
    verify_logits: Option<CudaSlice<bf16>>,
    verify_hyper: CudaSlice<bf16>,
    mtp_hyper_out: CudaSlice<bf16>,
    mtp_preds_dev: CudaSlice<u32>,
    mtp_preds_host: PinnedBuf<u32>,
    mtp_sample_out: CudaSlice<i32>,
    mtp_sample_host: PinnedBuf<i32>,
    mtp_logits: Option<CudaSlice<bf16>>,
    verify_graphs: GraphCache<(usize, usize, bool, bool)>,
    mtp_step_graphs: GraphCache<(usize, bool, bool)>,
}

/// Multi-slot batched decode runtime (`1..=MAX_QWEN4_BATCH` concurrent sequences) with static
/// per-layer device pointer tables and CUDA graphs keyed on `(batch, any_sparse, fused_argmax)`.
struct BatchRuntime {
    max_batch: usize,
    extra_slots: Vec<ExtraSlotState>,
    slot_ids_dev: CudaSlice<i32>,
    positions_dev: CudaSlice<i32>,
    rope_deltas_dev: CudaSlice<i32>,
    next_tokens_dev: CudaSlice<u32>,
    batch_logits: Option<CudaSlice<bf16>>,
    batch_sample_out: CudaSlice<i32>,
    layer_ptrs: Vec<LayerBatchPtrs>,
    ple_hist_ptrs: Vec<Option<CudaSlice<u64>>>,
    ple_conv_ptrs: Vec<Option<CudaSlice<u64>>>,
    graphs: GraphCache<(usize, bool, bool)>,
    spec: Option<BatchSpecRuntime>,
}

impl BatchRuntime {
    #[expect(
        clippy::too_many_lines,
        reason = "builds static per-layer GDN, QSA, and PLE device pointer tables in one pass"
    )]
    fn build_ptr_tables(
        stream: &Arc<CudaStream>,
        slot0_layers: &[LayerState],
        slot0_ple: &[Option<PleState>],
        extra_slots: &[ExtraSlotState],
    ) -> anyhow::Result<BatchPtrTables> {
        let max_batch = 1 + extra_slots.len();
        let num_layers = slot0_layers.len();
        let mut layer_ptrs = Vec::with_capacity(num_layers);
        let mut ple_hist_ptrs = Vec::with_capacity(num_layers);
        let mut ple_conv_ptrs = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let entry = match &slot0_layers[l] {
                LayerState::Linear(_) => {
                    let mut convs = Vec::with_capacity(max_batch);
                    let mut recs = Vec::with_capacity(max_batch);
                    for s in 0..max_batch {
                        let st = if s == 0 {
                            &slot0_layers[l]
                        } else {
                            &extra_slots[s - 1].layers[l]
                        };
                        let LayerState::Linear(g) = st else {
                            unreachable!("layer types match across slots");
                        };
                        convs.push(g.conv.device_ptr(stream).0);
                        recs.push(g.recurrent.device_ptr(stream));
                    }
                    LayerBatchPtrs::Linear {
                        conv_ptrs: stream.clone_htod(&convs)?,
                        rec_ptrs: stream.clone_htod(&recs)?,
                    }
                }
                LayerState::Full(q0) => {
                    let is_bf16 = matches!(q0.kv, QsaKvCache::Bf16 { .. });
                    let is_nvfp4 = matches!(q0.kv, QsaKvCache::Nvfp4Host { .. });
                    let mut tails = Vec::with_capacity(max_batch);
                    let mut kcomps = Vec::with_capacity(max_batch);
                    let mut k_or_kq = Vec::with_capacity(max_batch);
                    let mut v_or_ks = Vec::with_capacity(max_batch);
                    let mut v_quant_ptrs = Vec::with_capacity(max_batch);
                    let mut v_scale_ptrs = Vec::with_capacity(max_batch);
                    for s in 0..max_batch {
                        let st = if s == 0 {
                            &slot0_layers[l]
                        } else {
                            &extra_slots[s - 1].layers[l]
                        };
                        let LayerState::Full(q) = st else {
                            unreachable!("layer types match across slots");
                        };
                        tails.push(q.idx_tail.device_ptr(stream).0);
                        kcomps.push(q.k_comp_cache.device_ptr_u64(stream));
                        match &q.kv {
                            QsaKvCache::Bf16 { k, v } => {
                                k_or_kq.push(k.device_ptr(stream).0);
                                v_or_ks.push(v.device_ptr(stream).0);
                            }
                            QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s }
                            | QsaKvCache::Fp8Host { k_q, k_s, v_q, v_s }
                            | QsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                                k_or_kq.push(k_q.device_ptr(stream).0);
                                v_or_ks.push(k_s.device_ptr(stream).0);
                                v_quant_ptrs.push(v_q.device_ptr(stream).0);
                                v_scale_ptrs.push(v_s.device_ptr(stream).0);
                            }
                        }
                    }
                    let kv = if is_bf16 {
                        QsaKvBatchPtrs::Bf16 {
                            k_ptrs: stream.clone_htod(&k_or_kq)?,
                            v_ptrs: stream.clone_htod(&v_or_ks)?,
                        }
                    } else {
                        QsaKvBatchPtrs::Quant {
                            k_q_ptrs: stream.clone_htod(&k_or_kq)?,
                            k_s_ptrs: stream.clone_htod(&v_or_ks)?,
                            v_q_ptrs: stream.clone_htod(&v_quant_ptrs)?,
                            v_s_ptrs: stream.clone_htod(&v_scale_ptrs)?,
                            nvfp4: is_nvfp4,
                        }
                    };
                    LayerBatchPtrs::Full(QsaBatchPtrs {
                        kv,
                        idx_tail_ptrs: stream.clone_htod(&tails)?,
                        k_comp_ptrs: stream.clone_htod(&kcomps)?,
                    })
                }
            };
            layer_ptrs.push(entry);

            if slot0_ple[l].is_some() {
                let mut hists = Vec::with_capacity(max_batch);
                let mut convs = Vec::with_capacity(max_batch);
                for s in 0..max_batch {
                    let ple = if s == 0 {
                        slot0_ple[l].as_ref()
                    } else {
                        extra_slots[s - 1].ple_states[l].as_ref()
                    };
                    let p = ple.expect("PLE layer present across all slots");
                    hists.push(p.token_hist.device_ptr(stream).0);
                    convs.push(p.conv.device_ptr(stream).0);
                }
                ple_hist_ptrs.push(Some(stream.clone_htod(&hists)?));
                ple_conv_ptrs.push(Some(stream.clone_htod(&convs)?));
            } else {
                ple_hist_ptrs.push(None);
                ple_conv_ptrs.push(None);
            }
        }
        Ok(BatchPtrTables {
            layers: layer_ptrs,
            ple_hist: ple_hist_ptrs,
            ple_conv: ple_conv_ptrs,
        })
    }
}

/// Shared speculative-verify rollback snapshots, verify logits/predictions, and captured
/// target verify CUDA graphs (used by both bundled MTP and external DFlash 2 drafters).
struct VerifyRuntime {
    /// Per-layer GDN conv rollback snapshots (`[MAX_QWEN4_VERIFY, 3, conv_dim]`).
    gdn_conv_hist: Vec<CudaSlice<bf16>>,
    /// Per-layer recorded normalized GDN keys (`[MAX_QWEN4_VERIFY, nk * 128]`).
    gdn_rec_k: Vec<CudaSlice<f32>>,
    /// Per-layer recorded GDN values (`[MAX_QWEN4_VERIFY, nv * 128]`).
    gdn_rec_v: Vec<CudaSlice<f32>>,
    /// Per-layer recorded GDN `(decay, beta)` pairs (`[MAX_QWEN4_VERIFY, nv * 2]`).
    gdn_rec_db: Vec<CudaSlice<f32>>,
    /// PLE dilated conv rollback snapshots (`[MAX_QWEN4_VERIFY, 9, hc_h]`).
    ple_conv_hist: Option<CudaSlice<bf16>>,
    /// Per-layer QSA `idx_tail` rollback snapshots (`[MAX_QWEN4_VERIFY, 4, idx_head_dim]`).
    qsa_idx_tail_hist: Vec<CudaSlice<bf16>>,
    /// Per-layer QSA compressed group key staging for 1-leaf tree verify (`[idx_head_dim]`).
    qsa_leaf_k_comp: Vec<CudaSlice<bf16>>,
    /// Device parent row index (`0..=w-2`, where `w-2` = linear chain) for 1-leaf 2-branch tree verify.
    branch_parent_dev: CudaSlice<i32>,
    /// Whether confidence-gated 1-leaf 2-branch tree verification is enabled (`SIPHON_MTP_TREE=0` disables).
    tree_enabled: bool,
    /// Cumulative `(branched_rounds, leaf_wins)` counters for the current sequence.
    tree_branched_rounds: usize,
    tree_leaf_wins: usize,
    /// Verify logits for all `W` rows (`[MAX_QWEN4_VERIFY, vocab_size]`).
    verify_logits: CudaSlice<bf16>,
    /// Verify greedy argmax predictions (`[MAX_QWEN4_VERIFY]`).
    verify_preds: CudaSlice<u32>,
    /// Verify sampled predictions (`[MAX_QWEN4_VERIFY]`).
    verify_sample_out: CudaSlice<i32>,
    /// Pinned host bounce buffer for async `verify_preds` D2H readback.
    verify_preds_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `verify_sample_out` D2H readback.
    verify_sample_host: PinnedBuf<i32>,
    /// Captured CUDA graphs for `W`-token target verify passes, keyed on `(w, sparse, fused_argmax)`.
    verify_graphs: GraphCache<(usize, bool, bool)>,
    /// Captured CUDA graphs for post-verify state commits, keyed on `(slot, on_aux_stream)`.
    commit_graphs: GraphCache<(usize, bool)>,
    /// Single device-slot post-verify commit graph (keyed on `on_aux_stream`), reading
    /// `slot_dev[0]` written by `qwen4_spec_accept` so commit runs with zero host round-trip.
    commit_devslot_graphs: GraphCache<bool>,
    /// Pre-uploaded device pointer table (`6 * num_gdn_layers` u64s) for single-launch batched GDN commit.
    gdn_commit_ptrs: Option<CudaSlice<u64>>,
    /// Pre-uploaded device pointer table (`2 * num_qsa_layers` u64s) for single-launch batched QSA commit.
    qsa_commit_ptrs: Option<CudaSlice<u64>>,
    /// Pre-uploaded device pointer table (`3 * num_ple_layers` u64s) for single-launch batched PLE commit.
    ple_commit_ptrs: Option<CudaSlice<u64>>,
    /// Number of PLE layers represented in `ple_commit_ptrs`.
    num_ple_layers: usize,
    /// Device scalar (`i32[1]`) holding accepted slot (`0..=7`) written by `qwen4_spec_accept`.
    slot_dev: CudaSlice<i32>,
    /// Device PLE token history (`i64[2]`) updated by `qwen4_spec_accept`.
    ple_hist_dev: CudaSlice<i64>,
    /// Packed GPU-accept output (`[accepted, keep, emitted[0..8], last_conf_bits]`, 11 u32s = 44 B).
    accept_out_dev: CudaSlice<u32>,
    /// Pinned host bounce buffer for single-transfer 44-byte `accept_out_dev` D2H readback.
    accept_out_host: PinnedBuf<u32>,
    /// Dedicated event signaling completion of async `aux_stream` target-state commit.
    commit_done_event: CudaEvent,
    /// `true` while an overlapped `aux_stream` target-state commit is in flight.
    aux_commit_pending: bool,
    /// GPU timing events (zero extra syncs) for exact hardware Phase C / draft / verify timing.
    ev_phc_start: CudaEvent,
    ev_phc_end: CudaEvent,
    ev_draft_end: CudaEvent,
    ev_verify_end: CudaEvent,
    /// `true` when `ev_phc_start..ev_phc_end` holds a clean (non-capture) previous Phase C measurement.
    ev_phc_valid: bool,
}

impl VerifyRuntime {
    fn new(stream: &Arc<CudaStream>, cfg: &Qwen4Config) -> anyhow::Result<Self> {
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg.linear_conv_dim();
        let nk = cfg.linear_num_key_heads;
        let nv = cfg.linear_num_value_heads;
        let has_ple = (0..cfg.num_hidden_layers).any(|l| cfg.has_ple(l));

        let mut gdn_conv_hist = Vec::new();
        let mut gdn_rec_k = Vec::new();
        let mut gdn_rec_v = Vec::new();
        let mut gdn_rec_db = Vec::new();
        let mut qsa_idx_tail_hist = Vec::new();
        let mut qsa_leaf_k_comp = Vec::new();
        for lt in &cfg.layer_types {
            match lt {
                siphon::Qwen4LayerType::LinearAttention => {
                    gdn_conv_hist
                        .push(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 3 * conv_dim)?);
                    gdn_rec_k.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nk * 128)?);
                    gdn_rec_v.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nv * 128)?);
                    gdn_rec_db.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nv * 2)?);
                }
                siphon::Qwen4LayerType::FullAttention => {
                    qsa_idx_tail_hist.push(
                        stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 4 * cfg.indexer_head_dim)?,
                    );
                    qsa_leaf_k_comp.push(stream.alloc_zeros::<bf16>(cfg.indexer_head_dim)?);
                }
            }
        }
        let ple_conv_hist = if has_ple {
            Some(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 9 * hc_h)?)
        } else {
            None
        };
        let tree_enabled = std::env::var("SIPHON_MTP_TREE").ok().as_deref() != Some("0");

        Ok(Self {
            gdn_conv_hist,
            gdn_rec_k,
            gdn_rec_v,
            gdn_rec_db,
            ple_conv_hist,
            qsa_idx_tail_hist,
            qsa_leaf_k_comp,
            branch_parent_dev: stream.alloc_zeros::<i32>(1)?,
            tree_enabled,
            tree_branched_rounds: 0,
            tree_leaf_wins: 0,
            verify_logits: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * cfg.vocab_size)?,
            verify_preds: stream.alloc_zeros::<u32>(MAX_QWEN4_VERIFY)?,
            verify_sample_out: stream.alloc_zeros::<i32>(MAX_QWEN4_VERIFY)?,
            verify_preds_host: PinnedBuf::zeros(stream, MAX_QWEN4_VERIFY)?,
            verify_sample_host: PinnedBuf::zeros(stream, MAX_QWEN4_VERIFY)?,
            verify_graphs: GraphCache::default(),
            commit_graphs: GraphCache::default(),
            commit_devslot_graphs: GraphCache::default(),
            gdn_commit_ptrs: None,
            qsa_commit_ptrs: None,
            ple_commit_ptrs: None,
            num_ple_layers: 0,
            slot_dev: stream.alloc_zeros::<i32>(1)?,
            ple_hist_dev: stream.alloc_zeros::<i64>(2)?,
            accept_out_dev: stream.alloc_zeros::<u32>(11)?,
            accept_out_host: PinnedBuf::zeros(stream, 11)?,
            commit_done_event: sync_event(stream)?,
            aux_commit_pending: false,
            ev_phc_start: stream
                .context()
                .new_event(None)
                .context("creating ev_phc_start")?,
            ev_phc_end: stream
                .context()
                .new_event(None)
                .context("creating ev_phc_end")?,
            ev_draft_end: stream
                .context()
                .new_event(None)
                .context("creating ev_draft_end")?,
            ev_verify_end: stream
                .context()
                .new_event(None)
                .context("creating ev_verify_end")?,
            ev_phc_valid: false,
        })
    }
}

/// Precomputed MTP `T1` + `h_mtp` produced by fusing post-verify MTP sync with the next round's
/// MTP draft LM-head execution mode (keyed in CUDA graph caches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MtpHeadMode {
    /// Fused NVFP4/FP8 argmax + top-1 confidence (greedy drafting).
    Greedy,
    /// Fused NVFP4 compact logits + single-CTA coupled Gumbel-max sampling (`T > 0`).
    FusedSampled,
    /// Full BF16 logits into `scratch.logits` (fallback / DMTP non-greedy T1).
    FullLogits,
}

impl MtpHeadMode {
    const fn tag(self) -> u8 {
        match self {
            Self::FullLogits => 0,
            Self::Greedy => 1,
            Self::FusedSampled => 2,
        }
    }
}

/// Encodes `Sampling` into `race::DraftRace` (`8 × u32`) for fused device-side Gumbel-max drafting.
fn draft_race_words(sampling: Sampling) -> [u32; 8] {
    [
        sampling.temperature.to_bits(),
        sampling.seed as u32,
        (sampling.seed >> 32) as u32,
        sampling.top_k.min(i32::MAX as u32),
        sampling.top_p.to_bits(),
        sampling.min_p.to_bits(),
        1.0_f32.to_bits(),
        0,
    ]
}

/// Metadata when a fused post-verify MTP pass has already computed the next round's
/// `T1` proposal at the end of a speculative round.
#[derive(Clone, Copy, Debug)]
struct PendingMtpT1 {
    /// Target sequence position at which this `T1` proposes the next token.
    pos: usize,
    /// Anchor (`root_token`) that was fed to MTP to produce this `T1`.
    root_token: u32,
    /// `true` when produced with fused argmax (only `pending_t1_tok` is valid, not `scratch.logits`).
    greedy_only: bool,
    /// Sampling parameters when `pending_t1_tok` was produced by `MtpHeadMode::FusedSampled`.
    sampled_for: Option<Sampling>,
}

/// Draft-only Four-Over-Six NVFP4 copy of `lm_head` (`[vocab, 2048]`, ~286 MiB) used by MTP
/// greedy drafting to cut 1-row LM-head bandwidth by ~1.8x while preserving 100% full-vocab
/// coverage and exact top-1 softmax confidence. Target verify always uses exact FP8/BF16 `lm_head`.
struct MtpNvfp4LmHead {
    w: CudaSlice<u8>,
    s: CudaSlice<u8>,
    s2: CudaSlice<f32>,
    vocab: usize,
}

impl MtpNvfp4LmHead {
    fn from_lm_head(
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<Option<Self>> {
        if lm_head.k() != 2048 {
            return Ok(None);
        }
        let vocab = lm_head.rows();
        let k = lm_head.k();
        let mut w = stream.alloc_zeros::<u8>(vocab * (k / 2))?;
        let mut s = stream.alloc_zeros::<u8>(vocab * (k / 16))?;
        let mut s2 = stream.alloc_zeros::<f32>(vocab)?;
        match lm_head {
            Qwen4DenseMatrix::Bf16 { w: src, .. } => {
                ops.quantize_nvfp4_rows_bf16(stream, src, &mut w, &mut s, &mut s2, vocab, k)?;
            }
            Qwen4DenseMatrix::Fp8(fp8) => {
                ops.quantize_nvfp4_rows_fp8(
                    stream, &fp8.q, &fp8.scale, &mut w, &mut s, &mut s2, vocab, k,
                )?;
            }
            Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => {
                // Target `lm_head` is already fast native INT8 (`dp4a`) or NVFP4; reuse it
                // directly without duplicating ~274 MiB of VRAM on 24 GB GPUs.
                return Ok(None);
            }
        }
        stream.synchronize()?;
        Ok(Some(Self { w, s, s2, vocab }))
    }
}

/// Device buffers and CUDA graphs for bundled 1-layer MTP speculative decoding.
struct MtpRuntime {
    /// MTP layer 0 QSA KV cache + indexer state.
    state: QsaState,
    /// Post-step-0 `idx_tail` snapshot (`[4, indexer_head_dim]`) for exact MTP rollback.
    idx_tail_post0: CudaSlice<bf16>,
    /// Device position counter for MTP layer 0.
    pos_dev: CudaSlice<i32>,
    /// Logical number of `(H_i, x_{i+1})` pairs currently in MTP's KV cache.
    pos: usize,
    /// Pre-final-mixer 4-stream hidden state of the last committed target token (`[hc_h]`).
    last_target_hyper: CudaSlice<bf16>,
    /// Saved pre-mixer 4-stream hidden states for all verify rows (`[MAX_QWEN4_VERIFY, hc_h]`).
    verify_hyper: CudaSlice<bf16>,
    /// MTP input token embeddings (`[max_chunk, hidden]`).
    embed_in: CudaSlice<bf16>,
    /// Normalized MTP token embeddings (`[max_chunk, hidden]`).
    embed_norm: CudaSlice<bf16>,
    /// Projected MTP token embeddings (`[max_chunk, hidden]`).
    embed_proj: CudaSlice<bf16>,
    /// MTP input 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_in: CudaSlice<bf16>,
    /// Normalized MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_norm: CudaSlice<bf16>,
    /// Projected MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    hyper_proj: CudaSlice<bf16>,
    /// Output 4-stream hidden buffer of a 1-token MTP draft step (`[hc_h]`).
    hyper_out: CudaSlice<bf16>,
    /// Post-final-HC single-stream hidden state (`[hidden]`) right before `lm_head` (for DMTP T1).
    last_h_mtp: CudaSlice<bf16>,
    /// Draft-only NVFP4 copy of `lm_head` for fast full-vocab MTP greedy + confidence.
    nvfp4_lm_head: Option<MtpNvfp4LmHead>,
    /// Semantic spherical K-means FlashHead cluster index (`~3.5 MiB`) for fast language-agnostic
    /// draft LM-head evaluation (`budget_tiles * 16` tokens instead of 96K-248K).
    flashhead: Option<MtpFlashHead>,
    /// Per-16-row tile `sum_exp` partials (`[ceil(vocab / 16)]`) for exact full-vocab `T1` confidence.
    argmax_sum_exp: CudaSlice<f32>,
    /// Per-16-row tile 2nd-best logit partials (`[ceil(vocab / 16)]`) for exact global top-2 extraction.
    argmax_vals2: CudaSlice<f32>,
    /// Per-16-row tile 2nd-best vocab ID partials (`[ceil(vocab / 16)]`) for exact global top-2 extraction.
    argmax_idxs2: CudaSlice<i32>,
    /// Device token ID (`u32[1]`) of the most recent MTP `T1` proposal.
    pending_t1_tok: CudaSlice<u32>,
    /// Device top-1 softmax probability (`f32[1]`) of the most recent MTP `T1` proposal.
    pending_t1_conf: CudaSlice<f32>,
    /// Packed 16-byte device metadata (`[top1_tok, conf1_bits, top2_tok, conf2_bits]`) for
    /// single-transfer D2H readback during adaptive greedy + 1-leaf tree drafting.
    pending_t1_meta: CudaSlice<u32>,
    /// Pinned host bounce buffer for async `pending_t1_meta` (`[4]`) D2H readback.
    pending_t1_meta_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `pending_t1_tok` (`[1]`) D2H readback.
    pending_t1_tok_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `pending_t1_conf` (`[1]`) D2H readback.
    pending_t1_conf_host: PinnedBuf<f32>,
    /// Pinned host bounce buffer for async `draft_tokens_dev` (`[MAX_QWEN4_DRAFT]`) D2H readback.
    draft_tokens_host: PinnedBuf<u32>,
    /// Device staging buffer (`u32[MAX_QWEN4_DRAFT]`) for sync-free D2D draft chaining into verify.
    draft_tokens_dev: CudaSlice<u32>,
    /// Device `race::DraftRace` words (`u32[8]`) for fused coupled Gumbel-max sampled drafting.
    draft_race_dev: CudaSlice<u32>,
    /// Last `Sampling` uploaded to `draft_race_dev` (avoids redundant per-round H2D copies).
    last_draft_race: Option<Sampling>,
    /// Device target token position (`i32[1]`) for coupled Gumbel-max draw key inside MTP graphs.
    sample_pos_dev: CudaSlice<i32>,
    /// Metadata when a fused post-verify MTP pass has already computed next round's `T1` + `h_mtp`.
    pending_t1: Option<PendingMtpT1>,
    /// Whether online confidence-gated dynamic-K early stopping is enabled for bundled MTP.
    adaptive_enabled: bool,
    /// Online confidence-calibration and GPU-timing controller for adaptive-K bundled MTP.
    adaptive: MtpAdaptiveController,
    /// Timestamp right after the previous round's Phase B verify sync (for measuring Phase C).
    prev_verify_done: Option<Instant>,
    /// `true` when the previous round's Phase C (`commit + fused_t1`) performed no graph captures.
    prev_phase_c_clean: bool,
    /// Cooldown rounds remaining before re-enabling the fast 64K+special MTP draft vocab shortlist
    /// (set to 16 after 2+ rare tokens in one round or 2 consecutive rounds seeing a rare token
    /// in `[65536..248000)`, e.g. CJK/multilingual generation).
    shortlist_cooldown: u32,
    /// Consecutive rounds that emitted a token in `[65536..248000)`.
    rare_streak: u8,
    /// Zero-latency CPU n-gram prompt/history suffix lookup drafter gated by Phase-C `T1`.
    prompt_lookup: PromptLookup,
    /// Captured CUDA graphs for 1-token MTP draft steps, keyed on
    /// `(sparse, head_mode, shortlist, prefer_flashhead)`.
    draft_graphs: GraphCache<(bool, MtpHeadMode, bool, bool)>,
    /// Captured CUDA graphs for post-verify MTP KV sync (`1..=MAX_QWEN4_VERIFY` rows),
    /// keyed on `(sync_rows, sparse)`.
    sync_graphs: GraphCache<(usize, bool)>,
    /// Captured CUDA graphs for fused post-verify MTP sync + next-round `T1` proposal,
    /// keyed on `(keep_rows, sparse, head_mode, shortlist)`.
    fused_graphs: GraphCache<(usize, bool, MtpHeadMode, bool)>,
}

/// Top-64K BPE merge head + Qwen 4 special-token tail (`[248000..vocab)`) for fast MTP drafting.
/// Adaptive MTP draft LM-head shortlist: covers `[0..96_000) U [248_000..vocab)` (~96.3K of
/// 248.3K tokens, 2.58x less NVFP4 LM-head bandwidth per draft step). Qwen4's tiktoken vocabulary
/// is >95% ASCII/English/code through token 94,336 with a sharp CJK cliff at ~96,000, so 96K
/// avoids false English cooldowns while flipping to full-vocab mode within 1-2 rounds on CJK.
const MTP_SHORTLIST_HEAD: usize = 96_000;
const MTP_SHORTLIST_TAIL: usize = 248_000;
const MTP_SHORTLIST_COOLDOWN: u32 = 16;

impl MtpRuntime {
    /// Returns the static draft LM-head shortlist `(head_limit, tail_start)` when cooldown is 0.
    /// When cooldown is non-zero (e.g., CJK/multilingual tokens outside `[0..96K)`), returns `None`
    /// so `mtp_forward` automatically engages FlashHead semantic clusters instead of slow full-vocab
    /// evaluation.
    #[must_use]
    const fn active_shortlist(&self, vocab: usize) -> Option<(usize, usize)> {
        if self.shortlist_cooldown == 0
            && vocab > MTP_SHORTLIST_TAIL
            && MTP_SHORTLIST_HEAD < MTP_SHORTLIST_TAIL
        {
            Some((MTP_SHORTLIST_HEAD, MTP_SHORTLIST_TAIL))
        } else {
            None
        }
    }

    /// Updates adaptive shortlist cooldown from target-emitted tokens so multilingual/CJK
    /// generation automatically falls back to full-vocab drafting with zero acceptance loss,
    /// while isolated rare English/code/math tokens (~2%) keep the 3.8x faster 64K shortlist active.
    fn note_emitted_tokens(&mut self, tokens: &[u32], vocab: usize) {
        if vocab <= MTP_SHORTLIST_TAIL {
            return;
        }
        let rare_count = tokens
            .iter()
            .filter(|&&t| (MTP_SHORTLIST_HEAD..MTP_SHORTLIST_TAIL).contains(&(t as usize)))
            .count();
        if rare_count >= 2 {
            self.rare_streak = 2;
            self.shortlist_cooldown = MTP_SHORTLIST_COOLDOWN;
        } else if rare_count == 1 {
            self.rare_streak = self.rare_streak.saturating_add(1);
            if self.rare_streak >= 2 {
                self.shortlist_cooldown = MTP_SHORTLIST_COOLDOWN;
            } else {
                self.shortlist_cooldown = self.shortlist_cooldown.saturating_sub(1);
            }
        } else {
            self.rare_streak = 0;
            self.shortlist_cooldown = self.shortlist_cooldown.saturating_sub(1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "initializes MTP KV/scratch buffers and quantizes draft-only NVFP4 lm_head"
    )]
    fn new(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
        cfg: &Qwen4Config,
        capacity: usize,
        max_chunk: usize,
        kv_mode: Qwen4KvMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let nvfp4_lm_head = MtpNvfp4LmHead::from_lm_head(stream, ops, lm_head)?;
        let flashhead = if let Some(nv) = &nvfp4_lm_head {
            MtpFlashHead::build_or_load(stream, linear, ops, &nv.w, &nv.s, &nv.s2, nv.vocab)?
        } else if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head
            && nv.k == 2048
        {
            MtpFlashHead::build_or_load(stream, linear, ops, &nv.w, &nv.s, &nv.s2, nv.rows)?
        } else {
            None
        };
        let tiles = cfg.vocab_size.div_ceil(16);
        let prompt_lookup_enabled =
            std::env::var("SIPHON_PROMPT_LOOKUP").ok().as_deref() != Some("0");

        Ok(Self {
            state: QsaState::alloc(stream, capacity, cfg, kv_mode, indexer_mode, pools)?,
            idx_tail_post0: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
            pos_dev: stream.alloc_zeros::<i32>(2)?,
            pos: 0,
            last_target_hyper: stream.alloc_zeros::<bf16>(hc_h)?,
            verify_hyper: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * hc_h)?,
            embed_in: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_norm: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_proj: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            hyper_in: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_norm: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_proj: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_out: stream.alloc_zeros::<bf16>(hc_h)?,
            last_h_mtp: stream.alloc_zeros::<bf16>(h)?,
            nvfp4_lm_head,
            flashhead,
            argmax_sum_exp: stream.alloc_zeros::<f32>(tiles)?,
            argmax_vals2: stream.alloc_zeros::<f32>(tiles)?,
            argmax_idxs2: stream.alloc_zeros::<i32>(tiles)?,
            pending_t1_tok: stream.alloc_zeros::<u32>(1)?,
            pending_t1_conf: stream.alloc_zeros::<f32>(1)?,
            pending_t1_meta: stream.alloc_zeros::<u32>(4)?,
            pending_t1_meta_host: PinnedBuf::zeros(stream, 4)?,
            pending_t1_tok_host: PinnedBuf::zeros(stream, 1)?,
            pending_t1_conf_host: PinnedBuf::zeros(stream, 1)?,
            draft_tokens_host: PinnedBuf::zeros(stream, MAX_QWEN4_DRAFT)?,
            draft_tokens_dev: stream.alloc_zeros::<u32>(MAX_QWEN4_DRAFT)?,
            draft_race_dev: stream.alloc_zeros::<u32>(8)?,
            last_draft_race: None,
            sample_pos_dev: stream.alloc_zeros::<i32>(2)?,
            pending_t1: None,
            adaptive_enabled: true,
            adaptive: MtpAdaptiveController::default(),
            prev_verify_done: None,
            prev_phase_c_clean: false,
            shortlist_cooldown: 0,
            rare_streak: 0,
            prompt_lookup: PromptLookup::new(prompt_lookup_enabled),
            draft_graphs: GraphCache::default(),
            sync_graphs: GraphCache::default(),
            fused_graphs: GraphCache::default(),
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        stream.memset_zeros(&mut self.pos_dev)?;
        stream.memset_zeros(&mut self.state.idx_tail)?;
        stream.memset_zeros(&mut self.idx_tail_post0)?;
        self.pos = 0;
        self.pending_t1 = None;
        self.last_draft_race = None;
        self.adaptive.reset_sequence();
        self.prev_verify_done = None;
        self.prev_phase_c_clean = false;
        self.shortlist_cooldown = 0;
        self.rare_streak = 0;
        self.prompt_lookup.reset();
        Ok(())
    }
}

#[derive(Debug)]
struct Scratch {
    max_chunk: usize,
    max_groups: usize,
    token_ids: CudaSlice<u32>,
    next_token: CudaSlice<u32>,
    pos_dev: CudaSlice<i32>,
    hyper: CudaSlice<bf16>,
    hyper_normed: CudaSlice<bf16>,
    hc_down: CudaSlice<bf16>,
    hc_down_partials: CudaSlice<f32>,
    hc_up: CudaSlice<bf16>,
    hc_inj_logits: CudaSlice<bf16>,
    hc_inj_w: CudaSlice<f32>,
    hc_inv_rms: CudaSlice<f32>,
    mixed: CudaSlice<bf16>,
    block_out: CudaSlice<bf16>,
    // Shared scratch reused across PLE / GDN / QSA
    qkv: CudaSlice<bf16>,
    conv_qkv: CudaSlice<bf16>,
    z_or_q: CudaSlice<bf16>,
    core_or_gate: CudaSlice<bf16>,
    normed_or_attn: CudaSlice<bf16>,
    b_in: CudaSlice<bf16>,
    a_in: CudaSlice<bf16>,
    k_proj: CudaSlice<bf16>,
    v_proj: CudaSlice<bf16>,
    idx_qk: CudaSlice<bf16>,
    q_idx: CudaSlice<bf16>,
    selected_groups: CudaSlice<i32>,
    idx_scores: CudaSlice<f32>,
    qsa_host_stage: Option<QsaHostStage>,
    qsa_split: Option<QsaSplitScratch>,
    gdn_chunk: GdnChunkScratch,
    ple_embed: CudaSlice<bf16>,
    ple_val: CudaSlice<bf16>,
    // MoE scratch
    router_logits: CudaSlice<bf16>,
    router_done: CudaSlice<u32>,
    gdn_qk_done: CudaSlice<u32>,
    gdn_head_done: CudaSlice<u32>,
    topk_ids: CudaSlice<i32>,
    topk_weights: CudaSlice<f32>,
    moe_dedup_meta: CudaSlice<u32>,
    moe_dedup_count: CudaSlice<i32>,
    moe_down_part: CudaSlice<bf16>,
    shared_gate_proj: CudaSlice<bf16>,
    shared_up_proj: CudaSlice<bf16>,
    shared_act: CudaSlice<bf16>,
    shared_out: CudaSlice<bf16>,
    shared_gate: CudaSlice<bf16>,
    expert_mid: CudaSlice<bf16>,
    expert_group: Qwen4ExpertGroupScratch,
    // Output logits for the last row (`[vocab_size]`)
    logits: CudaSlice<bf16>,
    // Fused LM-head tile-argmax partials (`[MAX_QWEN4_BATCH, ceil(vocab_size / 16)]`)
    argmax_vals: CudaSlice<f32>,
    argmax_idxs: CudaSlice<i32>,
    sample_out: CudaSlice<i32>,
}

impl Scratch {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "allocates all Qwen 4 activation, GDN chunk, QSA, PLE, and MoE scratch buffers in one place"
    )]
    fn new(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        max_chunk: usize,
        max_groups: usize,
        kv_mode: Qwen4KvMode,
        need_verify: bool,
        high_headroom: bool,
        low_headroom: bool,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg
            .linear_conv_dim()
            .max(cfg.num_attention_heads * cfg.head_dim * 2);
        let v_dim = cfg
            .linear_value_dim()
            .max(cfg.num_attention_heads * cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;

        Ok(Self {
            max_chunk,
            max_groups,
            token_ids: stream.alloc_zeros::<u32>(max_chunk)?,
            next_token: stream.alloc_zeros::<u32>(1)?,
            pos_dev: stream.alloc_zeros::<i32>(2)?,
            hyper: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_normed: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_down: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_lowrank)?,
            hc_down_partials: stream
                .alloc_zeros::<f32>(8 * 64 * (cfg.hc_lowrank + cfg.hc_count))?,
            hc_up: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_inj_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_count)?,
            hc_inj_w: stream.alloc_zeros::<f32>(max_chunk * cfg.hc_count)?,
            hc_inv_rms: stream.alloc_zeros::<f32>(max_chunk * cfg.hc_count)?,
            mixed: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            block_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            conv_qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            z_or_q: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            core_or_gate: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            normed_or_attn: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            b_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            a_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            k_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            v_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            idx_qk: stream.alloc_zeros::<bf16>(max_chunk * idx_dim)?,
            q_idx: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.indexer_n_heads * cfg.indexer_head_dim)?,
            selected_groups: stream.alloc_zeros::<i32>(max_chunk * group_budget)?,
            idx_scores: {
                let mg = max_groups.max(1);
                let min_tile = if low_headroom {
                    IDX_SCORE_LOW_TILE
                } else {
                    IDX_SCORE_TILE
                };
                let max_floats = if high_headroom {
                    IDX_SCORE_HIGH_MAX_FLOATS
                } else {
                    IDX_SCORE_MAX_FLOATS
                };
                let score_rows = (max_floats / mg).max(min_tile).min(max_chunk);
                stream.alloc_zeros::<f32>(score_rows * mg)?
            },
            qsa_host_stage: if matches!(kv_mode, Qwen4KvMode::Fp8Host | Qwen4KvMode::Nvfp4Host) {
                Some(QsaHostStage::new(
                    stream,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    max_chunk,
                    max_groups,
                )?)
            } else {
                None
            },
            qsa_split: if kv_mode == Qwen4KvMode::Fp8 {
                let split_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                Some(QsaSplitScratch::new(
                    stream,
                    split_rows,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                )?)
            } else {
                None
            },
            gdn_chunk: GdnChunkScratch::new(
                stream,
                max_chunk.min(HIGH_HEADROOM_QWEN4_CHUNK),
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
            )?,
            ple_embed: stream.alloc_zeros::<bf16>(max_chunk * cfg.ple_dim())?,
            ple_val: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            router_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.num_experts)?,
            router_done: stream.alloc_zeros::<u32>(1)?,
            gdn_qk_done: stream.alloc_zeros::<u32>(cfg.linear_num_key_heads.max(1))?,
            gdn_head_done: stream.alloc_zeros::<u32>(cfg.linear_num_value_heads.max(1))?,
            topk_ids: stream.alloc_zeros::<i32>(max_chunk * cfg.num_experts_per_tok)?,
            topk_weights: stream.alloc_zeros::<f32>(max_chunk * cfg.num_experts_per_tok)?,
            moe_dedup_meta: stream.alloc_zeros::<u32>(cfg.num_experts * 12)?,
            moe_dedup_count: stream.alloc_zeros::<i32>(2)?,
            moe_down_part: stream.alloc_zeros::<bf16>(64 * cfg.num_experts_per_tok * h)?,
            shared_gate_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_up_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_act: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            shared_gate: stream.alloc_zeros::<bf16>(max_chunk)?,
            expert_mid: stream.alloc_zeros::<bf16>(
                max_chunk * cfg.num_experts_per_tok * cfg.moe_intermediate_size,
            )?,
            expert_group: Qwen4ExpertGroupScratch::new(
                stream,
                max_chunk,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                h,
            )?,
            logits: stream.alloc_zeros::<bf16>(cfg.vocab_size)?,
            argmax_vals: {
                let argmax_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                stream.alloc_zeros::<f32>(argmax_rows * cfg.vocab_size.div_ceil(16))?
            },
            argmax_idxs: {
                let argmax_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                stream.alloc_zeros::<i32>(argmax_rows * cfg.vocab_size.div_ceil(16))?
            },
            sample_out: stream.alloc_zeros::<i32>(1)?,
        })
    }
}

/// Single BF16 projection `(w, x, out)` dispatched through [`DenseLinear::gemm_bf16`].
pub(crate) struct Bf16Proj<'a> {
    w: CudaView<'a, bf16>,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> Bf16Proj<'a> {
    pub(crate) fn new(
        w: &'a impl DeviceIn<bf16>,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            w: w.view(),
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Single dense projection `(w, x, out)` where `w` is either BF16 or per-row FP8
/// ([`Qwen4DenseMatrix`]), dispatched through [`DenseLinear::run`].
pub(crate) struct DenseProj<'a> {
    w: &'a Qwen4DenseMatrix,
    x: CudaView<'a, bf16>,
    out: CudaViewMut<'a, bf16>,
}

impl<'a> DenseProj<'a> {
    pub(crate) fn new(
        w: &'a Qwen4DenseMatrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            w,
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Prefetches the leading `bytes` of an underlying [`Prefetch`] buffer into L2.
struct PrefetchPrefix<'a> {
    inner: &'a dyn Prefetch,
    bytes: usize,
}

impl Prefetch for PrefetchPrefix<'_> {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        let (ptr, total) = self.inner.device_bytes(stream);
        (ptr, total.min(self.bytes))
    }
}

fn dense_prefetch(m: &Qwen4DenseMatrix) -> &dyn Prefetch {
    match m {
        Qwen4DenseMatrix::Bf16 { w, .. } => w,
        Qwen4DenseMatrix::Fp8(fp8) => &fp8.q,
        Qwen4DenseMatrix::Int8(int8) => &int8.q,
        Qwen4DenseMatrix::Nvfp4(nv) => &nv.w,
    }
}

fn push_dense_prefetch<'a>(out: &mut Vec<&'a dyn Prefetch>, m: &'a Qwen4DenseMatrix) {
    match m {
        Qwen4DenseMatrix::Bf16 { w, .. } => out.push(w),
        Qwen4DenseMatrix::Fp8(fp8) => out.push(&fp8.q),
        Qwen4DenseMatrix::Int8(int8) => out.push(&int8.q),
        Qwen4DenseMatrix::Nvfp4(nv) => {
            out.push(&nv.w);
            out.push(&nv.s);
        }
    }
}

fn prefetch_dense_list(
    linear: &Linear,
    stream: &CudaStream,
    mats: &[&Qwen4DenseMatrix],
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(mats.len() * 2);
    for &m in mats {
        push_dense_prefetch(&mut items, m);
    }
    linear.prefetch(stream, &items, pace)
}

fn prefetch_dense_list_with_extra(
    linear: &Linear,
    stream: &CudaStream,
    mats: &[&Qwen4DenseMatrix],
    extra: Option<&dyn Prefetch>,
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(mats.len() * 2 + 1);
    for &m in mats {
        push_dense_prefetch(&mut items, m);
    }
    if let Some(e) = extra {
        items.push(e);
    }
    linear.prefetch(stream, &items, pace)
}

fn prefetch_final_hc_and_lm_head(
    linear: &Linear,
    stream: &CudaStream,
    final_hc: &HyperConnectionWeights,
    lm_head: &Qwen4DenseMatrix,
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(6);
    push_dense_prefetch(&mut items, &final_hc.input_mix_down);
    push_dense_prefetch(&mut items, &final_hc.input_mix_up);
    if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head {
        let w_prefix = PrefetchPrefix {
            inner: &nv.w,
            bytes: 21 << 20,
        };
        let s_prefix = PrefetchPrefix {
            inner: &nv.s,
            bytes: 3 << 20,
        };
        items.push(&w_prefix);
        items.push(&s_prefix);
        linear.prefetch(stream, &items, pace)
    } else {
        let lm_prefix = PrefetchPrefix {
            inner: dense_prefetch(lm_head),
            bytes: 24 << 20,
        };
        items.push(&lm_prefix);
        linear.prefetch(stream, &items, pace)
    }
}

/// Reusable device scratch for pre-quantized INT8 activations (`[max_rows, max_k]` + `[max_rows]` scales).
#[derive(Debug)]
struct Int8ActScratch {
    q: CudaSlice<i8>,
    scale: CudaSlice<f32>,
}

impl Int8ActScratch {
    fn new(stream: &Arc<CudaStream>, max_rows: usize, max_elems: usize) -> anyhow::Result<Self> {
        Ok(Self {
            q: stream.alloc_zeros::<i8>(max_elems.max(1))?,
            scale: stream.alloc_zeros::<f32>(max_rows.max(1))?,
        })
    }
}

/// Combined BF16 / FP8 / INT8 / NVFP4 dense dispatcher.
#[derive(Debug)]
pub(crate) struct DenseLinear {
    linear: Linear,
    linear_fp8: LinearFp8,
    linear_nvfp4: LinearNvfp4,
    nvfp4_scratch: Mutex<Option<Nvfp4Rows>>,
    int8_scratch: Mutex<Option<Int8ActScratch>>,
    rows: LinearRows,
    cublaslt: Option<CublasLt>,
}

impl DenseLinear {
    pub(crate) fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        cubins: &Cubins<'_>,
    ) -> anyhow::Result<Self> {
        let cublaslt = if CublasLt::should_use() {
            Some(CublasLt::new(stream)?)
        } else {
            None
        };
        Ok(Self {
            linear: Linear::load_with(ctx, cubins)?,
            linear_fp8: LinearFp8::load_with(ctx, cubins)?,
            linear_nvfp4: LinearNvfp4::load_with(ctx, cubins)?,
            nvfp4_scratch: Mutex::new(None),
            int8_scratch: Mutex::new(None),
            rows: LinearRows::load_with(ctx, cubins)?,
            cublaslt,
        })
    }

    pub(crate) fn reserve_nvfp4_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<()> {
        let mut guard = self
            .nvfp4_scratch
            .lock()
            .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
        *guard = Some(Nvfp4Rows::new_dynamic(stream, max_rows, max_elems)?);
        Ok(())
    }

    pub(crate) fn reserve_int8_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<()> {
        let mut guard = self
            .int8_scratch
            .lock()
            .map_err(|e| anyhow::anyhow!("int8_scratch lock poisoned: {e}"))?;
        *guard = Some(Int8ActScratch::new(stream, max_rows, max_elems)?);
        Ok(())
    }

    pub(crate) fn reserve_cublaslt_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_k: usize,
        max_out_elems: usize,
    ) -> anyhow::Result<()> {
        if let Some(lt) = &self.cublaslt {
            lt.reserve_fp8_scratch(stream, max_rows * max_k, max_rows, max_out_elems)?;
        }
        Ok(())
    }

    pub(crate) fn gemm_bf16(
        &self,
        stream: &CudaStream,
        products: &mut [Bf16Proj<'_>],
        m: usize,
    ) -> anyhow::Result<()> {
        if let Some(lt) = &self.cublaslt {
            for p in products.iter_mut() {
                let k = p.x.len() / m;
                let n = p.out.len() / m;
                lt.gemm_bf16(stream, &p.w, &p.x, &mut p.out, m, n, k)?;
            }
            return Ok(());
        }
        if m == 1 {
            // Keep tiny k=2048 BF16 projections (router + shared_gate <= 257, GDN a/b = 64) on
            // `LinearRows` so `m == 1` is bit-identical to `m == 2..=8` in `--fp8-dense` parity,
            // without altering BF16 HC down (`k = 8192`).
            let total_out: usize = products.iter().map(|p| p.out.len()).sum();
            if total_out <= 260
                && !products.is_empty()
                && products[0].x.len() == 2048
                && self.rows.supports(2048)
            {
                let mut rps: Vec<RowsProduct<'_>> = products
                    .iter_mut()
                    .map(|p| RowsProduct::bf16(&p.w, &p.x, &mut p.out))
                    .collect();
                return self.rows.run(stream, &mut rps, 1, Start::Early);
            }
            let mut gemvs: Vec<Gemv<'_, bf16>> = products
                .iter_mut()
                .map(|p| Gemv::new(&p.w, &p.x, &mut p.out))
                .collect();
            return self.linear.gemv_bf16(stream, &mut gemvs, Start::Early);
        }
        if (2..=32).contains(&m)
            && !products.is_empty()
            && products[0].x.len().is_multiple_of(m)
            && self.rows.supports(products[0].x.len() / m)
        {
            let mut rps: Vec<RowsProduct<'_>> = products
                .iter_mut()
                .map(|p| RowsProduct::bf16(&p.w, &p.x, &mut p.out))
                .collect();
            return self.rows.run(stream, &mut rps, m, Start::Early);
        }
        let mut gemms: Vec<Gemm<'_, bf16>> = products
            .iter_mut()
            .map(|p| Gemm::new(&p.w, &p.x, &mut p.out))
            .collect();
        self.linear.gemm_bf16(stream, &mut gemms, m)
    }

    /// Runs a homogeneous batch of BF16, FP8, or NVFP4 projections sharing `k` and `m`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches BF16, FP8, and NVFP4 linear paths across row shapes"
    )]
    pub(crate) fn run(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        products: &mut [DenseProj<'_>],
        m: usize,
        fp8_scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        if products.is_empty() {
            return Ok(());
        }
        // Handle heterogeneous BF16 + FP8 batches (e.g. QSA `q_proj` in FP8 with `k/v/idx_qk`
        // kept in BF16 under `Qwen4DensePrecision::Fp8KeepSensitive`) without duplicating call
        // sites. The common homogeneous case skips allocation completely.
        let first_fp8 = products[0].w.is_fp8();
        let first_int8 = products[0].w.is_int8();
        let first_nvfp4 = products[0].w.is_nvfp4();
        let homogeneous = products.iter().all(|p| {
            p.w.is_fp8() == first_fp8
                && p.w.is_int8() == first_int8
                && p.w.is_nvfp4() == first_nvfp4
        });
        if !homogeneous {
            let mut bf16s = Vec::new();
            let mut fp8s = Vec::new();
            let mut int8s = Vec::new();
            let mut nvfp4s = Vec::new();
            for p in products.iter_mut() {
                let x = p.x.slice(..);
                let out = p.out.slice_mut(..);
                match p.w {
                    Qwen4DenseMatrix::Bf16 { w, .. } => bf16s.push(Bf16Proj {
                        w: w.view(),
                        x,
                        out,
                    }),
                    Qwen4DenseMatrix::Fp8(_) => fp8s.push(DenseProj { w: p.w, x, out }),
                    Qwen4DenseMatrix::Int8(_) => int8s.push(DenseProj { w: p.w, x, out }),
                    Qwen4DenseMatrix::Nvfp4(_) => nvfp4s.push(DenseProj { w: p.w, x, out }),
                }
            }
            if !nvfp4s.is_empty() {
                self.run(stream, ops, &mut nvfp4s, m, fp8_scratch)?;
            }
            if !int8s.is_empty() {
                self.run(stream, ops, &mut int8s, m, fp8_scratch)?;
            }
            if !fp8s.is_empty() {
                self.run(stream, ops, &mut fp8s, m, fp8_scratch)?;
            }
            if !bf16s.is_empty() {
                self.gemm_bf16(stream, &mut bf16s, m)?;
            }
            return Ok(());
        }
        if first_int8 {
            let k = products[0].w.k();
            let shared_x_ptr = products[0].x.device_ptr(stream).0;
            let same_x = products
                .iter()
                .all(|p| p.x.device_ptr(stream).0 == shared_x_ptr && p.x.len() >= m * k);
            if m == 1 && k.is_multiple_of(16) && k <= 8192 {
                if same_x && products.len() <= 4 {
                    let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        segs[i] = (
                            im.q.device_ptr(stream).0,
                            im.scale.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            im.rows,
                        );
                    }
                    // SAFETY: segment buffers match `[im.rows, k]` INT8 weights, `[im.rows]`
                    // scales, `[im.rows]` BF16 outputs, and `[k]` BF16 input on `stream`.
                    return unsafe {
                        self.linear.int8_gemv_1row(
                            stream,
                            &segs[..products.len()],
                            shared_x_ptr,
                            k,
                            Start::Early,
                        )
                    };
                }
                for p in products.iter_mut() {
                    let Qwen4DenseMatrix::Int8(im) = p.w else {
                        unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                    };
                    let seg = [(
                        im.q.device_ptr(stream).0,
                        im.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        im.rows,
                    )];
                    // SAFETY: single segment matches `[im.rows, k]` INT8 weight and `[k]` BF16 input.
                    unsafe {
                        self.linear.int8_gemv_1row(
                            stream,
                            &seg,
                            p.x.device_ptr(stream).0,
                            k,
                            Start::Early,
                        )?;
                    }
                }
                return Ok(());
            }

            let mut guard = self
                .int8_scratch
                .lock()
                .map_err(|e| anyhow::anyhow!("int8_scratch lock poisoned: {e}"))?;
            let need_elems = m * k;
            let needs_alloc = match guard.as_ref() {
                None => true,
                Some(s) => s.q.len() < need_elems || s.scale.len() < m,
            };
            if needs_alloc {
                *guard = Some(Int8ActScratch::new(
                    stream,
                    m.max(2048),
                    need_elems.max(2048 * 8192),
                )?);
            }
            let scratch = guard.as_mut().expect("int8_scratch initialized");
            if same_x {
                self.linear.int8_quantize_rows(
                    stream,
                    &products[0].x,
                    &mut scratch.q,
                    &mut scratch.scale,
                    m,
                    k,
                )?;
                if m >= 16 && k.is_multiple_of(64) {
                    for p in products.iter_mut() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        self.linear.int8_gemm_tc(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &im.q,
                            &im.scale,
                            &mut p.out,
                            m,
                            im.rows,
                            k,
                        )?;
                    }
                    return Ok(());
                }
                if m > 32 && k.is_multiple_of(32) {
                    for p in products.iter_mut() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        ops.gemm_int8_tc(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &im.q,
                            &im.scale,
                            &mut p.out,
                            m,
                            im.rows,
                            k,
                        )?;
                    }
                    return Ok(());
                }
                if products.len() <= 4 && k.is_multiple_of(16) {
                    let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        segs[i] = (
                            im.q.device_ptr(stream).0,
                            im.scale.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            im.rows,
                        );
                    }
                    // SAFETY: segment buffers match `[im.rows, k]` INT8 weights and `[m, im.rows]` outputs.
                    return unsafe {
                        self.linear.int8_rows_dp4a(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &segs[..products.len()],
                            m,
                            k,
                            Start::Early,
                        )
                    };
                }
            }
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Int8(im) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                };
                if !same_x {
                    self.linear.int8_quantize_rows(
                        stream,
                        &p.x,
                        &mut scratch.q,
                        &mut scratch.scale,
                        m,
                        k,
                    )?;
                }
                if m >= 16 && k.is_multiple_of(64) {
                    self.linear.int8_gemm_tc(
                        stream,
                        &scratch.q,
                        &scratch.scale,
                        &im.q,
                        &im.scale,
                        &mut p.out,
                        m,
                        im.rows,
                        k,
                    )?;
                } else if m > 32 && k.is_multiple_of(32) {
                    ops.gemm_int8_tc(
                        stream,
                        &scratch.q,
                        &scratch.scale,
                        &im.q,
                        &im.scale,
                        &mut p.out,
                        m,
                        im.rows,
                        k,
                    )?;
                } else {
                    let seg = [(
                        im.q.device_ptr(stream).0,
                        im.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        im.rows,
                    )];
                    // SAFETY: single segment matches `[im.rows, k]` INT8 weight and `[m, im.rows]` output.
                    unsafe {
                        self.linear.int8_rows_dp4a(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &seg,
                            m,
                            k,
                            Start::Early,
                        )?;
                    }
                }
            }
            return Ok(());
        }
        if first_nvfp4 {
            let k = products[0].w.k();
            // For prompt prefill (`m >= 256`) or batched decode (`m >= 64 && ctas >= 16`,
            // using deterministic Split-K NVFP4 TC for narrow-N shapes like `out_proj`/`o_proj`
            // `N = 2048`), dispatch each qualifying projection to native Blackwell `mxf4nvf4` /
            // Ada FP8 Tensor Core GEMM (1x weight read), while keeping narrow `N <= 512`
            // projections (e.g. QSA `k_proj`/`v_proj`) on `linear_nvfp4_mma_rows` without demoting
            // wide siblings like `q_proj` (`N = 8192`).
            let proj_wants_tc = |p: &DenseProj<'_>| {
                p.w.rows().is_multiple_of(32)
                    && (m >= 256 || (m >= 64 && m.div_ceil(64) * p.w.rows().div_ceil(128) >= 16))
            };
            let any_tc = k.is_multiple_of(128) && products.iter().any(proj_wants_tc);
            if any_tc {
                let mut guard = self
                    .nvfp4_scratch
                    .lock()
                    .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
                if let Some(scratch) = guard.as_mut() {
                    let shared_x_ptr = products[0].x.device_ptr(stream).0;
                    let same_x = products
                        .iter()
                        .all(|p| p.x.device_ptr(stream).0 == shared_x_ptr && p.x.len() >= m * k);
                    if same_x {
                        // SAFETY: `products[0].x` holds at least `m * k` valid BF16 elements on `stream`.
                        unsafe {
                            self.linear_nvfp4.quantize_acts_raw(
                                stream,
                                shared_x_ptr,
                                m,
                                k,
                                scratch,
                            )?;
                        }
                    }
                    let mut narrow_segs = [(0u64, 0u64, 0u64, 0u64, 0usize); 4];
                    let mut narrow_cnt = 0usize;
                    let mut narrow_total_n = 0usize;
                    let mut narrow_fallback_idxs = [0usize; 4];
                    let mut narrow_fallback_cnt = 0usize;
                    let can_mma_rows = same_x
                        && products.len() <= 4
                        && matches!(k, 256 | 512 | 2048 | 4096 | 8192);
                    for (idx, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        if proj_wants_tc(p) {
                            if !same_x {
                                let proj_x_ptr = p.x.device_ptr(stream).0;
                                // SAFETY: `p.x` holds at least `m * k` valid BF16 elements on `stream`.
                                unsafe {
                                    self.linear_nvfp4
                                        .quantize_acts_raw(stream, proj_x_ptr, m, k, scratch)?;
                                }
                            }
                            let (weight_ptr, _) = nv.w.device_ptr(stream);
                            let (scale_ptr, _) = nv.s.device_ptr(stream);
                            let (outer_ptr, _) = nv.s2.device_ptr(stream);
                            let (out_ptr, _) = p.out.device_ptr_mut(stream);
                            // SAFETY: `nv` buffers match `[nv.rows, nv.k]` NVFP4 layout and `p.out` holds `m * nv.rows` BF16.
                            unsafe {
                                self.linear_nvfp4.gemm_raw_quantized(
                                    stream, weight_ptr, scale_ptr, outer_ptr, scratch, out_ptr, m,
                                    nv.rows, nv.rows, k,
                                )?;
                            }
                        } else if can_mma_rows && narrow_total_n + nv.rows <= 36_864 {
                            narrow_segs[narrow_cnt] = (
                                nv.w.device_ptr(stream).0,
                                nv.s.device_ptr(stream).0,
                                nv.s2.device_ptr(stream).0,
                                p.out.device_ptr_mut(stream).0,
                                nv.rows,
                            );
                            narrow_cnt += 1;
                            narrow_total_n += nv.rows;
                        } else {
                            narrow_fallback_idxs[narrow_fallback_cnt] = idx;
                            narrow_fallback_cnt += 1;
                        }
                    }
                    drop(guard);
                    if narrow_cnt > 0 {
                        ops.linear_nvfp4_mma_rows(
                            stream,
                            &narrow_segs[..narrow_cnt],
                            shared_x_ptr,
                            m,
                            k,
                        )?;
                    }
                    for &idx in &narrow_fallback_idxs[..narrow_fallback_cnt] {
                        let p = &mut products[idx];
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        ops.lm_head_nvfp4_rows(
                            stream, &nv.w, &nv.s, &nv.s2, &p.x, &mut p.out, m, nv.rows, nv.k,
                        )?;
                    }
                    return Ok(());
                }
            }
            if products.len() <= 4 && matches!(k, 256 | 512 | 2048 | 4096 | 8192) {
                let x_ptr = products[0].x.device_ptr(stream).0;
                let same_x = products
                    .iter()
                    .all(|p| p.x.device_ptr(stream).0 == x_ptr && p.x.len() >= m * k);
                let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
                if same_x && total_n <= 36_864 {
                    let mut segs = [(0u64, 0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        segs[i] = (
                            nv.w.device_ptr(stream).0,
                            nv.s.device_ptr(stream).0,
                            nv.s2.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            nv.rows,
                        );
                    }
                    return ops.linear_nvfp4_mma_rows(stream, &segs[..products.len()], x_ptr, m, k);
                }
            }
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8/NVFP4 batch");
                };
                ops.lm_head_nvfp4_rows(
                    stream, &nv.w, &nv.s, &nv.s2, &p.x, &mut p.out, m, nv.rows, nv.k,
                )?;
            }
            return Ok(());
        }
        let is_fp8 = products[0].w.is_fp8();
        let k = products[0].w.k();
        if !is_fp8 {
            let mut bf16s: Vec<Bf16Proj<'_>> = products
                .iter_mut()
                .map(|p| match p.w {
                    Qwen4DenseMatrix::Bf16 { w, .. } => Bf16Proj::new(w, &p.x, &mut p.out),
                    Qwen4DenseMatrix::Fp8(_)
                    | Qwen4DenseMatrix::Int8(_)
                    | Qwen4DenseMatrix::Nvfp4(_) => {
                        unreachable!(
                            "DenseLinear::run requires homogeneous BF16/FP8/INT8/NVFP4 batch"
                        )
                    }
                })
                .collect();
            return self.gemm_bf16(stream, &mut bf16s, m);
        }

        if let Some(lt) = &self.cublaslt
            && lt.supports_fp8()
            && k.is_multiple_of(16)
            && products.iter().all(|p| p.w.rows().is_multiple_of(16))
        {
            let mut raw = Self::as_fp8_raw_gemms(products);
            return lt.gemm_fp8_raw_batch(stream, ops, &mut raw, m);
        }

        if (1..=128).contains(&m) && products.len() <= 4 && matches!(k, 512 | 2048 | 4096) {
            let x_ptr = products[0].x.device_ptr(stream).0;
            let same_x = products
                .iter()
                .all(|p| p.x.device_ptr(stream).0 == x_ptr && p.x.len() >= m * k);
            let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
            // Route dense projections and compact draft heads (`total_n <= 36864`, `m <= 32`)
            // plus small L2-resident projections like MTP `fc_hidden` (`total_n <= 4096`, `m <= 128`)
            // to our evict-first PDL Tensor Core kernel (bit-exact `m=1 == m=2..=32` and avoids
            // MXFP8 quant overhead), keeping full 248K `lm_head` on `LinearRows` and wide `m > 32`
            // batched projections on native FP8 Tensor Core GEMM (`gemm_raw`).
            let use_warp_rows = if m <= 32 {
                total_n <= 36_864
            } else {
                total_n <= 4096
            };
            if same_x && use_warp_rows {
                let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                for (i, p) in products.iter_mut().enumerate() {
                    let Qwen4DenseMatrix::Fp8(f) = p.w else {
                        unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch");
                    };
                    segs[i] = (
                        f.q.device_ptr(stream).0,
                        f.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        f.rows,
                    );
                }
                return ops.linear_fp8_warp_rows(stream, &segs[..products.len()], x_ptr, m, k);
            }
        }

        let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
        if ((1..=16).contains(&m) || ((1..=32).contains(&m) && total_n > 36_864))
            && self.rows.supports(k)
        {
            let mut rps: Vec<RowsProduct<'_>> = products
                .iter_mut()
                .map(|p| match p.w {
                    Qwen4DenseMatrix::Fp8(f) => RowsProduct::fp8_raw(
                        f.q.slice(..),
                        f.scale.slice(..),
                        f.rows,
                        f.k,
                        &p.x,
                        &mut p.out,
                    ),
                    Qwen4DenseMatrix::Bf16 { .. }
                    | Qwen4DenseMatrix::Int8(_)
                    | Qwen4DenseMatrix::Nvfp4(_) => {
                        unreachable!(
                            "DenseLinear::run requires homogeneous BF16/FP8/INT8/NVFP4 batch"
                        )
                    }
                })
                .collect();
            return self.rows.run(stream, &mut rps, m, Start::Early);
        }

        if m <= 32 && !self.rows.supports(k) {
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Fp8(f) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch");
                };
                let mut r0 = 0usize;
                while r0 < m {
                    let sub = (m - r0).min(8);
                    let x_sub = p.x.slice(r0 * f.k..(r0 + sub) * f.k);
                    let mut out_sub = p.out.slice_mut(r0 * f.rows..(r0 + sub) * f.rows);
                    ops.gemv_fp8_rows(
                        stream,
                        &f.q,
                        &f.scale,
                        &x_sub,
                        &mut out_sub,
                        sub,
                        f.rows,
                        f.k,
                    )?;
                    r0 += sub;
                }
            }
            return Ok(());
        }

        // Prefill (`m > 32`) or non-LinearRows `k` (`m > 8`): native Ada/Blackwell FP8 Tensor Cores.
        let mut raw = Self::as_fp8_raw_gemms(products);
        self.linear_fp8.gemm_raw(stream, &mut raw, m, fp8_scratch)
    }

    /// Whether pre-quantized FP8/MXFP8 epilogues can feed `linear_fp8.gemm_raw_quantized` directly.
    #[must_use]
    pub(crate) fn supports_mxfp8_prequant(&self) -> bool {
        self.cublaslt.is_none()
    }

    /// Runs a single prefill FP8 projection (`m > 32`) directly from pre-quantized MXFP8
    /// activations already written at offset 0 of `fp8_scratch`.
    pub(crate) fn run_quantized(
        &self,
        stream: &Arc<CudaStream>,
        weight: &Qwen4DenseMatrix,
        out: &mut CudaViewMut<'_, bf16>,
        m: usize,
        fp8_scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        let Qwen4DenseMatrix::Fp8(f) = weight else {
            anyhow::bail!("run_quantized requires an FP8 dense weight");
        };
        let mut raw = [Fp8RawGemmQuantized {
            values: f.q.slice(..),
            scales: f.scale.slice(..),
            rows: f.rows,
            k: f.k,
            x_offset: 0,
            out: out.slice_mut(..),
        }];
        self.linear_fp8
            .gemm_raw_quantized(stream, &mut raw, m, fp8_scratch)
    }

    /// Runs a fused LM-head projection + tile-argmax + partial reduction directly into
    /// `out_ids[m]` without materializing `[m, vocab]` logits in DRAM. Returns `Ok(true)` if
    /// the fused path ran, or `Ok(false)` when `lm_head` shape/backend requires the standard
    /// logits + argmax fallback.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "takes LM-head weight, input, partial buffers, and output token IDs across NVFP4/FP8/BF16 paths"
    )]
    pub(crate) fn lm_head_argmax(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        m: usize,
    ) -> anyhow::Result<bool> {
        if let Qwen4DenseMatrix::Int8(im) = lm_head {
            if m == 1 && im.k == 2048 {
                let tiles = self.linear.int8_lm_head_argmax_1row(
                    stream,
                    &im.q,
                    &im.scale,
                    x,
                    partial_vals,
                    partial_idxs,
                    im.rows,
                    Start::Early,
                )?;
                ops.argmax_partials(stream, partial_vals, partial_idxs, out_ids, 1, tiles, tiles)?;
                return Ok(true);
            }
            return Ok(false);
        }
        if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head {
            if nv.k == 2048 {
                if m == 1 {
                    ops.lm_head_nvfp4_argmax_1row(
                        stream,
                        &nv.w,
                        &nv.s,
                        &nv.s2,
                        x,
                        partial_vals,
                        partial_idxs,
                        out_ids,
                        nv.rows,
                    )?;
                    return Ok(true);
                }
                if m >= 48 && nv.rows.is_multiple_of(32) {
                    let mut guard = self
                        .nvfp4_scratch
                        .lock()
                        .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
                    if let Some(scratch) = guard.as_mut() {
                        let (weight_ptr, _) = nv.w.device_ptr(stream);
                        let (scale_ptr, _) = nv.s.device_ptr(stream);
                        let (outer_ptr, _) = nv.s2.device_ptr(stream);
                        // SAFETY: `nv` holds `[nv.rows, nv.k]` NVFP4 weights; partials sized by caller.
                        let tiles_n = unsafe {
                            self.linear_nvfp4.gemm_argmax_raw(
                                stream,
                                weight_ptr,
                                scale_ptr,
                                outer_ptr,
                                x,
                                nv.rows,
                                nv.k,
                                scratch,
                                partial_vals,
                                partial_idxs,
                                m,
                            )?
                        };
                        ops.argmax_partials(
                            stream,
                            partial_vals,
                            partial_idxs,
                            out_ids,
                            m,
                            tiles_n,
                            tiles_n,
                        )?;
                        return Ok(true);
                    }
                }
                if (2..=64).contains(&m) {
                    ops.lm_head_nvfp4_argmax_rows(
                        stream,
                        &nv.w,
                        &nv.s,
                        &nv.s2,
                        x,
                        partial_vals,
                        partial_idxs,
                        out_ids,
                        m,
                        nv.rows,
                    )?;
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.cublaslt.is_some() || !(1..=32).contains(&m) || lm_head.k() != 2048 {
            return Ok(false);
        }
        let vocab = lm_head.rows();
        let weight = match lm_head {
            Qwen4DenseMatrix::Bf16 { w, .. } => RowsWeight::Bf16(w.slice(..)),
            Qwen4DenseMatrix::Fp8(f) => RowsWeight::Fp8Raw {
                values: f.q.slice(..),
                scales: f.scale.slice(..),
                rows: f.rows,
                k: f.k,
            },
            Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => unreachable!("handled above"),
        };
        let stride = self.rows.run_argmax(
            stream,
            &weight,
            x,
            vocab,
            partial_vals,
            partial_idxs,
            m,
            Start::Early,
        )?;
        ops.argmax_partials(
            stream,
            partial_vals,
            partial_idxs,
            out_ids,
            m,
            stride,
            stride,
        )?;
        Ok(true)
    }

    fn as_fp8_raw_gemms<'b>(products: &'b mut [DenseProj<'_>]) -> Vec<Fp8RawGemm<'b>> {
        products
            .iter_mut()
            .map(|p| match p.w {
                Qwen4DenseMatrix::Fp8(f) => Fp8RawGemm {
                    values: f.q.slice(..),
                    scales: f.scale.slice(..),
                    rows: f.rows,
                    k: f.k,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                },
                Qwen4DenseMatrix::Bf16 { .. }
                | Qwen4DenseMatrix::Int8(_)
                | Qwen4DenseMatrix::Nvfp4(_) => {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch")
                }
            })
            .collect()
    }
}

/// Fixed-address pinned staging buffer for SSD-backed `mmap` PLE gather (`<= 5–10 MiB`),
/// allowing CPU-gathered rows from unpinned OS page-cache `mmap` shards to feed directly into
/// captured CUDA graphs with zero pinned RAM for the 19.1 GiB PLE table.
#[derive(Debug)]
enum PleStage {
    Fp8(HostMapped<u8>),
    Bf16(HostMapped<bf16>),
}

impl PleStage {
    fn for_weights(
        stream: &Arc<CudaStream>,
        weights: &Qwen4Weights,
        max_rows: usize,
        ple_dim: usize,
    ) -> anyhow::Result<Option<Self>> {
        let total = max_rows * ple_dim;
        for lw in &weights.layers {
            if let Some(ple) = &lw.ple {
                match &ple.ngram_table {
                    PleNgramTable::MmapFp8 { .. } => {
                        return Ok(Some(Self::Fp8(HostMapped::alloc_zeros(stream, total)?)));
                    }
                    PleNgramTable::MmapBf16 { .. }
                    | PleNgramTable::MmapHint4XL { .. }
                    | PleNgramTable::MmapNvfp4 { .. } => {
                        return Ok(Some(Self::Bf16(HostMapped::alloc_zeros(stream, total)?)));
                    }
                    PleNgramTable::Fp8 { .. } | PleNgramTable::Bf16 { .. } => {}
                }
            }
        }
        Ok(None)
    }

    fn as_bytes_mut(&mut self) -> anyhow::Result<&mut [u8]> {
        match self {
            Self::Fp8(buf) => buf.as_host_mut_slice(),
            Self::Bf16(buf) => {
                let slice = buf.as_host_mut_slice()?;
                let len = std::mem::size_of_val(slice);
                // SAFETY: `bf16` is `#[repr(transparent)]` over `u16` (2 initialized bytes, no
                // padding); mutably borrowing its backing bytes while `slice` is exclusively
                // borrowed is valid on little-endian targets where checkpoint bytes match `bf16`.
                Ok(unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), len) })
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches PLE gather across pinned HostMapped and staged SSD-mmap tables"
)]
fn run_ple_gather(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    table: &PleNgramTable,
    stage: Option<&PleStage>,
    token_ids: &impl DeviceIn<u32>,
    token_hist: &mut CudaSlice<i64>,
    multipliers: &CudaSlice<i64>,
    head_vocab_sizes: &CudaSlice<i64>,
    head_offsets: &CudaSlice<i64>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    heads_per_ngram: usize,
    ple_head_dim: usize,
    eos_id: i64,
) -> anyhow::Result<()> {
    match table {
        PleNgramTable::Fp8 { data, weight_scale } => ops.ple_gather_fp8(
            stream,
            data.slice(),
            *weight_scale,
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::Bf16 { data } => ops.ple_gather_bf16(
            stream,
            data.slice(),
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::MmapFp8 { weight_scale, .. } => {
            let Some(PleStage::Fp8(buf)) = stage else {
                bail!("missing FP8 PLE staging buffer for mmap PLE table");
            };
            ops.ple_dequant_staged_fp8(
                stream,
                buf.slice(),
                *weight_scale,
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
        PleNgramTable::MmapBf16 { .. }
        | PleNgramTable::MmapHint4XL { .. }
        | PleNgramTable::MmapNvfp4 { .. } => {
            let Some(PleStage::Bf16(buf)) = stage else {
                bail!("missing BF16 PLE staging buffer for mmap PLE table");
            };
            ops.ple_copy_staged_bf16(
                stream,
                buf.slice(),
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches read-only PLE gather across pinned HostMapped and staged SSD-mmap tables"
)]
fn run_ple_gather_readonly(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    table: &PleNgramTable,
    stage: Option<&PleStage>,
    token_ids: &impl DeviceIn<u32>,
    token_hist: &CudaSlice<i64>,
    multipliers: &CudaSlice<i64>,
    head_vocab_sizes: &CudaSlice<i64>,
    head_offsets: &CudaSlice<i64>,
    out: &mut impl DeviceOut<bf16>,
    branch_parent_ptr: Option<&CudaSlice<i32>>,
    rows: usize,
    heads_per_ngram: usize,
    ple_head_dim: usize,
    eos_id: i64,
) -> anyhow::Result<()> {
    match table {
        PleNgramTable::Fp8 { data, weight_scale } => ops.ple_gather_fp8_readonly(
            stream,
            data.slice(),
            *weight_scale,
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            branch_parent_ptr,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::Bf16 { data } => ops.ple_gather_bf16_readonly(
            stream,
            data.slice(),
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            branch_parent_ptr,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::MmapFp8 { weight_scale, .. } => {
            let Some(PleStage::Fp8(buf)) = stage else {
                bail!("missing FP8 PLE staging buffer for mmap PLE table");
            };
            ops.ple_dequant_staged_fp8(
                stream,
                buf.slice(),
                *weight_scale,
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
        PleNgramTable::MmapBf16 { .. }
        | PleNgramTable::MmapHint4XL { .. }
        | PleNgramTable::MmapNvfp4 { .. } => {
            let Some(PleStage::Bf16(buf)) = stage else {
                bail!("missing BF16 PLE staging buffer for mmap PLE table");
            };
            ops.ple_copy_staged_bf16(
                stream,
                buf.slice(),
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatches routed MoE experts across CPU AVX-512 offload, NVFP4, FP8-b128, and BF16"
)]
fn run_routed_experts(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    routed: &Qwen4RoutedExperts,
    layer_idx: usize,
    cpu_moe: Option<&mut CpuMoeRuntime>,
    x: &impl DeviceIn<bf16>,
    topk_ids: &CudaSlice<i32>,
    topk_weights: &CudaSlice<f32>,
    mid: &mut CudaSlice<bf16>,
    group_scratch: &mut Qwen4ExpertGroupScratch,
    shared_out: &impl DeviceIn<bf16>,
    shared_gate: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    top_k: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
    shared_ready: Option<&CudaEvent>,
) -> anyhow::Result<()> {
    if rows == 1
        && let Some(cpu) = cpu_moe
        && cpu.is_layer_enabled(layer_idx)
        && let Qwen4RoutedExperts::Nvfp4 {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
        } = routed
    {
        let cpu_k = cpu.cpu_slots().min(top_k);
        let gpu_k = top_k - cpu_k;
        {
            let (seq_counter, doorbell) = cpu.seq_and_doorbell_mut();
            ops.cpu_moe_doorbell_send(
                stream,
                x,
                topk_ids,
                topk_weights,
                seq_counter,
                doorbell,
                layer_idx,
                gpu_k,
                cpu_k,
                inter,
                hidden,
            )?;
        }
        if gpu_k > 0 {
            ops.experts_nvfp4_with_wait(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_w.slice(),
                gate_s.slice(),
                gate_s2,
                up_w.slice(),
                up_s.slice(),
                up_s2,
                down_w.slice(),
                down_s.slice(),
                down_s2,
                mid,
                shared_out,
                shared_gate,
                out,
                1,
                gpu_k,
                inter,
                hidden,
                shared_ready,
            )?;
        } else if let Some(ev) = shared_ready {
            stream.wait(ev)?;
        }
        ops.cpu_moe_wait_combine(
            stream,
            cpu.seq_counter(),
            cpu.doorbell_device(),
            shared_out,
            shared_gate,
            out,
            hidden,
            gpu_k > 0,
        )?;
        return Ok(());
    }
    match routed {
        Qwen4RoutedExperts::Nvfp4 {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_nvfp4_grouped_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                    shared_ready,
                )
            } else {
                ops.experts_nvfp4_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4RoutedExperts::Nvfp4GateUpFp8Down {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                if let Some(ev) = shared_ready {
                    stream.wait(ev)?;
                }
                ops.experts_nvfp4_gate_up_fp8_b128_down_grouped(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                )
            } else {
                ops.experts_nvfp4_gate_up_fp8_b128_down_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4RoutedExperts::Fp8Block128 {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_fp8_b128_grouped(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s,
                    up_w.slice(),
                    up_s,
                    down_w.slice(),
                    down_s,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                )
            } else {
                ops.experts_fp8_b128(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s,
                    up_w.slice(),
                    up_s,
                    down_w.slice(),
                    down_s,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                )
            }
        }
        Qwen4RoutedExperts::Bf16 { gate_up_w, down_w } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.experts_bf16(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_up_w.slice(),
                down_w.slice(),
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
        Qwen4RoutedExperts::Hint4 {
            variant,
            gate_up_w,
            gate_up_sel,
            gate_up_s,
            down_w,
            down_sel,
            down_s,
        } => ops.experts_hint4_with_wait(
            stream,
            *variant,
            x,
            topk_ids,
            topk_weights,
            gate_up_w.slice(),
            gate_up_sel.slice(),
            gate_up_s,
            down_w.slice(),
            down_sel.slice(),
            down_s,
            mid,
            group_scratch,
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
            shared_ready,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatches MTP routed experts across NVFP4, per-row FP8, and block-128 FP8"
)]
fn run_mtp_routed_experts(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    routed: &Qwen4MtpRoutedExperts,
    x: &impl DeviceIn<bf16>,
    topk_ids: &CudaSlice<i32>,
    topk_weights: &CudaSlice<f32>,
    mid: &mut CudaSlice<bf16>,
    group_scratch: &mut Qwen4ExpertGroupScratch,
    shared_out: &impl DeviceIn<bf16>,
    shared_gate: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    top_k: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
    shared_ready: Option<&CudaEvent>,
) -> anyhow::Result<()> {
    match routed {
        Qwen4MtpRoutedExperts::Nvfp4 {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_nvfp4_grouped_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                    shared_ready,
                )
            } else {
                ops.experts_nvfp4_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4MtpRoutedExperts::PerRowFp8 {
            gate_q,
            gate_s,
            up_q,
            up_s,
            down_q,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.mtp_experts_fp8(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_q,
                gate_s,
                up_q,
                up_s,
                down_q,
                down_s,
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
        Qwen4MtpRoutedExperts::Fp8Block128 {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.experts_fp8_b128(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
    }
}

/// Picks the throughput-optimal DMTP verify width `w` in `{2, 4, 6, 8}` (capped at `max_w`)
/// using MTP's exact full-vocab `T1` probability `t1_conf` and DMTP's per-step softmax
/// confidences `tail_conf`.
fn choose_dmtp_verify_width(max_w: usize, t1_conf: f32, tail_conf: &[f32]) -> usize {
    // Steady-state DMTP round times (ms) for verify widths 1..=8 (ratios govern width choice and
    // follow Qwen 4's unique-expert growth curve across widths).
    const ROUND_MS: [f64; MAX_QWEN4_DFLASH2_DRAFT + 1] =
        [2.45, 3.85, 4.10, 4.33, 4.55, 4.75, 4.93, 5.10];

    let mut best_w = 2usize;
    let mut best_rate = f64::NEG_INFINITY;
    let mut survival = 1.0_f64;
    let mut expected_toks = 1.0_f64;

    for w in 2..=max_w {
        let p = if w == 2 {
            f64::from(t1_conf.clamp(0.0, 1.0))
        } else {
            f64::from(tail_conf.get(w - 3).copied().unwrap_or(0.0).clamp(0.0, 1.0))
        };
        survival *= p;
        expected_toks += survival;
        if w.is_multiple_of(2) || w == max_w {
            let rate = expected_toks / ROUND_MS[w - 1];
            if rate > best_rate {
                best_rate = rate;
                best_w = w;
            }
        }
    }
    best_w
}

fn write_f32_le_slice(writer: &mut impl Write, data: &[f32]) -> anyhow::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` is plain 4-byte data with no padding; little-endian matches wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        writer.write_all(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    for &v in data {
        writer.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_le_slice(reader: &mut impl Read, dst: &mut [f32]) -> anyhow::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` is plain 4-byte data with no padding; little-endian matches wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        reader.read_exact(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 4];
        for out in dst.iter_mut() {
            reader.read_exact(&mut buf)?;
            *out = f32::from_le_bytes(buf);
        }
    }
    Ok(())
}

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

        Ok(Self {
            stream,
            aux_stream,
            fork_event,
            join_event,
            config,
            cpu_moe,
            weights,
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

    /// Runs one bundled MTP speculative decode round, drafting up to `draft_steps` tokens
    /// (`1..=MAX_QWEN4_DRAFT`) and verifying all `drafted + 1` tokens in one target forward pass
    /// with exact Gumbel-max coupled sampling (bit-exact with plain decode for both greedy and
    /// sampled). In greedy mode with adaptive stopping enabled (default), uses online calibrated
    /// confidence and GPU wall-clock timing to stop early (or skip to `k = 0` plain decode on
    /// ultra-low-confidence `T1`) whenever marginal gain falls below steady-state throughput.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel/graph fails.
    #[expect(
        clippy::too_many_lines,
        reason = "speculative draft, verify, and hybrid-state commit stay explicit in one flow"
    )]
    pub fn spec_step(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        self.wait_batch_spec_commit_only()?;
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );

        let k_max = draft_steps
            .min(MAX_QWEN4_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        let lookup_k_max = MAX_QWEN4_LOOKUP_DRAFT.min(self.capacity.saturating_sub(self.pos + 1));
        if k_max == 0 || self.mtp.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }
        self.ensure_active_mapped((self.pos + k_max.max(lookup_k_max) + 1).min(self.capacity))?;

        let hc_h = self.config.hc_hidden_size();
        let vocab = self.config.vocab_size;
        let old_pos = self.pos;
        let is_greedy = sampling.is_greedy();
        let use_fused_sampled = !is_greedy && self.has_mtp_conf();
        let use_adaptive = is_greedy && k_max >= 2 && self.mtp_adaptive() && self.has_mtp_conf();
        let use_adaptive_sampled = !is_greedy && k_max >= 2 && self.mtp_adaptive();

        let mut captured_any_graph = false;
        let mut raw_confs: [Option<f32>; MAX_QWEN4_DRAFT] = [None; MAX_QWEN4_DRAFT];
        let mut top2_toks = [0u32; MAX_QWEN4_DRAFT];
        let mut top2_confs = [0.0_f32; MAX_QWEN4_DRAFT];
        let mut surv_before = [0.0_f64; MAX_QWEN4_DRAFT];
        let mut draft = [0u32; MAX_QWEN4_LOOKUP_DRAFT];
        let mut used_lookup = false;

        // ------------------------------------------------------------------
        // Phase A: Draft up to `k_max` tokens recursively with MTP (captured 1-tok graph).
        // - When the previous round's fused post-verify pass already computed `T1` +
        //   `pending_t1_conf` + `mtp.hyper_out` + `mtp.idx_tail_post0` for `(old_pos, root_token)`,
        //   Phase A skips `step_i = 0` completely (saving 1 full MTP layer + LM head).
        // - In greedy mode, drafted token IDs chain device-to-device via `draft_tokens_dev`,
        //   eliminating CPU-GPU syncs completely in fixed-K mode (1 sync/round total) and on the
        //   final allowed draft step `k_max - 1` in adaptive mode.
        // - In adaptive greedy mode, exact renewal-reward early stopping reads only the 4-byte
        //   `pending_t1_conf` between intermediate steps and halts (or drops to `k = 0` plain
        //   decode when `T1` confidence is ultra-low) as soon as marginal gain drops below the
        //   online-calibrated global throughput rate.
        // ------------------------------------------------------------------
        let (
            drafted,
            draft_steps_run,
            post0_mtp_pos,
            synced_before_verify,
            t_verify_or_last_draft_start,
            last_conf_unread,
        ) = if is_greedy {
            let t_enter = Instant::now();
            let pending = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();

            let mut survival = 1.0_f64;
            let mut drafted = 0usize;
            let mut want_more = true;
            let mut synced_before_step = false;
            let mut last_conf_unread = false;

            let (start_step, post0_mtp_pos) = if let Some(p) = pending
                && p.pos == old_pos
                && p.root_token == root_token
            {
                let p0_pos = self.mtp.as_ref().expect("checked is_some").pos;
                drafted = 1;
                let has_lookup_cand = self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .prompt_lookup
                    .has_candidate(old_pos, root_token, lookup_k_max, true);
                if use_adaptive {
                    let meta_host = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_meta_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_meta)?;
                        self.stream.synchronize()?;
                        let s = mtp.pending_t1_meta_host.as_slice();
                        [s[0], s[1], s[2], s[3]]
                    };
                    let t1_tok = meta_host[0];
                    let c0 = f32::from_bits(meta_host[1]);
                    top2_toks[0] = meta_host[2];
                    top2_confs[0] = f32::from_bits(meta_host[3]);
                    surv_before[0] = 1.0;
                    let t_after_t1 = Instant::now();
                    synced_before_step = true;

                    if let Some(mtp) = &mut self.mtp {
                        if mtp.prev_phase_c_clean
                            && let Some(prev_done) = mtp.prev_verify_done.take()
                            && t_enter.saturating_duration_since(prev_done).as_secs_f64() * 1e3
                                < 2.0
                        {
                            let c_ms = t_after_t1
                                .saturating_duration_since(prev_done)
                                .as_secs_f64()
                                * 1e3;
                            mtp.adaptive.observe_phase_c(c_ms);
                        } else {
                            mtp.prev_verify_done = None;
                        }
                        mtp.prev_phase_c_clean = false;
                    }

                    let lookup_hit = if has_lookup_cand {
                        self.mtp
                            .as_ref()
                            .expect("checked is_some")
                            .prompt_lookup
                            .propose(old_pos, root_token, Some(t1_tok), lookup_k_max)
                    } else {
                        None
                    };
                    if let Some((ldraft, llen)) = lookup_hit {
                        draft[..llen].copy_from_slice(&ldraft[..llen]);
                        drafted = llen;
                        used_lookup = true;
                        want_more = false;
                    } else {
                        raw_confs[0] = Some(c0);
                        let (p0, skip_plain, cont) = {
                            let mtp = self.mtp.as_ref().expect("checked is_some");
                            let p0 = mtp.adaptive.calibrate_conf(0, c0);
                            let skip_plain = self.dflash2.is_none()
                                && mtp.adaptive.should_skip_to_plain_decode(p0);
                            let cont = mtp.adaptive.should_continue(1, p0, p0, k_max);
                            (p0, skip_plain, cont)
                        };
                        if skip_plain {
                            // Restore `pending_t1` so `step_internal` recognizes MTP KV is synced.
                            if let Some(mtp) = &mut self.mtp {
                                mtp.pending_t1 = Some(p);
                            }
                            let sparse_dec = (old_pos + 1) > self.config.indexer_budget;
                            let had_dec_graph =
                                self.decode_graphs.contains_key(&(sparse_dec, true));
                            let t_dec = Instant::now();
                            let tok = self.step_internal(root_token, true)?;
                            let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                            if let Some(mtp) = &mut self.mtp {
                                mtp.note_emitted_tokens(&[tok], vocab);
                                mtp.prompt_lookup.record_mtp_round();
                                mtp.adaptive
                                    .record_plain_decode(dec_ms, had_dec_graph, sparse_dec);
                                mtp.prev_verify_done = None;
                                mtp.prev_phase_c_clean = false;
                            }
                            return Ok(SpecStepResult {
                                tokens: vec![tok],
                                drafted: 0,
                                accepted: 0,
                            });
                        }
                        survival = p0;
                        want_more = cont;
                    }
                } else {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    if has_lookup_cand {
                        let t1_tok = {
                            let mtp = self.mtp.as_mut().expect("checked is_some");
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                            self.stream.synchronize()?;
                            mtp.pending_t1_tok_host.as_slice()[0]
                        };
                        synced_before_step = true;
                        let mtp = self.mtp.as_ref().expect("checked is_some");
                        if let Some((ldraft, llen)) = mtp.prompt_lookup.propose(
                            old_pos,
                            root_token,
                            Some(t1_tok),
                            lookup_k_max,
                        ) {
                            draft[..llen].copy_from_slice(&ldraft[..llen]);
                            drafted = llen;
                            used_lookup = true;
                            want_more = false;
                        } else {
                            want_more = k_max > 1;
                        }
                    } else {
                        want_more = k_max > 1;
                    }
                }
                (1usize, p0_pos)
            } else {
                let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prev_verify_done = None;
                    mtp.prev_phase_c_clean = false;
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                }
                (0usize, base_mtp_pos + 1)
            };

            let shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let use_shortlist = shortlist.is_some();

            let mut t_mark = Instant::now();
            let mut synced_before_verify = synced_before_step;

            for (step_i, raw_conf_slot) in raw_confs
                .iter_mut()
                .enumerate()
                .take(k_max)
                .skip(start_step)
            {
                if !want_more {
                    break;
                }
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                if step_i == 0 {
                    let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                    self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                    let pos_i32 = i32::try_from(cur_mtp_pos)?;
                    if let Some(mtp) = &mut self.mtp {
                        self.stream
                            .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                    }
                } else if let Some(mtp) = &mut self.mtp {
                    self.ops.mtp_chain_step(
                        &self.stream,
                        &mtp.hyper_out,
                        &mut mtp.hyper_in.slice_mut(..hc_h),
                        &mtp.pending_t1_tok,
                        &mut self.scratch.token_ids.slice_mut(..1),
                        Some(&mut mtp.draft_tokens_dev),
                        &mut mtp.pos_dev,
                        None,
                        hc_h,
                        (step_i > start_step).then_some(step_i - 1),
                        cur_mtp_pos,
                        old_pos + step_i,
                        self.rope_delta,
                    )?;
                }

                let prefer_fh = step_i >= 1
                    && self.dflash2.is_none()
                    && self
                        .mtp
                        .as_ref()
                        .expect("checked is_some")
                        .flashhead
                        .is_some();
                let mtp_key = (sparse_mtp, MtpHeadMode::Greedy, use_shortlist, prefer_fh);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    captured_any_graph = true;
                    let label = format!(
                        "qwen4_mtp_draft_s{}_m{}_v{}_f{}",
                        usize::from(mtp_key.0),
                        mtp_key.1.tag(),
                        usize::from(mtp_key.2),
                        usize::from(mtp_key.3)
                    );
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::Greedy,
                            shortlist,
                            true,
                            mtp_key.3,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }

                let t_step_start = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
                drafted = step_i + 1;

                if use_adaptive && drafted < k_max {
                    let meta_host = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_meta_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_meta)?;
                        self.stream.synchronize()?;
                        let s = mtp.pending_t1_meta_host.as_slice();
                        [s[0], s[1], s[2], s[3]]
                    };
                    let c_i = f32::from_bits(meta_host[1]);
                    let dt_step_ms = t_step_start.elapsed().as_secs_f64() * 1e3;
                    if synced_before_step && !need_capture {
                        self.mtp
                            .as_mut()
                            .expect("checked is_some")
                            .adaptive
                            .observe_draft_step(dt_step_ms);
                    }
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = Instant::now();
                    *raw_conf_slot = Some(c_i);
                    top2_toks[step_i] = meta_host[2];
                    top2_confs[step_i] = f32::from_bits(meta_host[3]);
                    surv_before[step_i] = if step_i == 0 { 1.0 } else { survival };
                    let mtp = self.mtp.as_ref().expect("checked is_some");
                    let p_i = mtp.adaptive.calibrate_conf(step_i, c_i);
                    survival = if step_i == 0 { p_i } else { survival * p_i };
                    want_more = mtp.adaptive.should_continue(drafted, survival, p_i, k_max);
                } else {
                    if use_adaptive {
                        last_conf_unread = true;
                        t_mark = t_step_start;
                    }
                    synced_before_verify = false;
                    synced_before_step = false;
                    want_more = !use_adaptive;
                }
            }

            (
                drafted,
                if used_lookup {
                    0
                } else {
                    drafted.saturating_sub(start_step)
                },
                post0_mtp_pos,
                synced_before_verify,
                t_mark,
                last_conf_unread,
            )
        } else if use_fused_sampled {
            // Fused sampled mode: device-side NVFP4 FlashHead/shortlist LM head + single-CTA
            // coupled Gumbel-max sampling (`race.cuh`), Phase C `T1` fusion, and confidence-gated
            // adaptive stopping + `k = 0` plain-decode skip when `use_adaptive_sampled` is active.
            let use_conf_adaptive_sampled = use_adaptive_sampled;
            let k_sampled_fixed = if use_conf_adaptive_sampled {
                k_max
            } else if use_adaptive_sampled {
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .adaptive
                    .choose_sampled_k(k_max)
            } else {
                k_max
            };
            if let Some(mtp) = &mut self.mtp
                && mtp.last_draft_race != Some(sampling)
            {
                let words = draft_race_words(sampling);
                self.stream.memcpy_htod(&words, &mut mtp.draft_race_dev)?;
                mtp.last_draft_race = Some(sampling);
            }
            let pending = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();
            let mut drafted = 0usize;
            let mut survival = 1.0_f64;
            let mut want_more = true;
            let mut synced_before_step = false;
            let mut synced_before_verify = false;
            let mut last_conf_unread = false;
            let mut t_mark = Instant::now();
            let (start_step, post0_mtp_pos) = if let Some(p) = pending
                && p.pos == old_pos
                && p.root_token == root_token
                && p.sampled_for == Some(sampling)
            {
                let p0_pos = self.mtp.as_ref().expect("checked is_some").pos;
                drafted = 1;
                let has_lookup_cand = self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .prompt_lookup
                    .has_candidate(old_pos, root_token, lookup_k_max, true);
                if use_conf_adaptive_sampled {
                    let (c0, t1_tok) = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                        if has_lookup_cand {
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                        }
                        self.stream.synchronize()?;
                        (
                            mtp.pending_t1_conf_host.as_slice()[0],
                            if has_lookup_cand {
                                mtp.pending_t1_tok_host.as_slice()[0]
                            } else {
                                0
                            },
                        )
                    };
                    let t_after_t1 = Instant::now();
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = t_after_t1;
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    let lookup_hit = if has_lookup_cand {
                        self.mtp
                            .as_ref()
                            .expect("checked is_some")
                            .prompt_lookup
                            .propose(old_pos, root_token, Some(t1_tok), lookup_k_max)
                    } else {
                        None
                    };
                    if let Some((ldraft, llen)) = lookup_hit {
                        draft[..llen].copy_from_slice(&ldraft[..llen]);
                        drafted = llen;
                        used_lookup = true;
                        want_more = false;
                    } else {
                        raw_confs[0] = Some(c0);
                        let (p0, cont) = {
                            let mtp = self.mtp.as_ref().expect("checked is_some");
                            let p0 = mtp.adaptive.calibrate_sampled_conf(0, c0);
                            let cont = mtp.adaptive.should_continue(1, p0, p0, k_max);
                            (p0, cont)
                        };
                        survival = p0;
                        want_more = cont;
                    }
                } else {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prev_verify_done = None;
                        mtp.prev_phase_c_clean = false;
                    }
                    if has_lookup_cand {
                        let t1_tok = {
                            let mtp = self.mtp.as_mut().expect("checked is_some");
                            mtp.pending_t1_tok_host
                                .copy_from_device(&self.stream, &mtp.pending_t1_tok)?;
                            self.stream.synchronize()?;
                            mtp.pending_t1_tok_host.as_slice()[0]
                        };
                        synced_before_step = true;
                        synced_before_verify = true;
                        t_mark = Instant::now();
                        let mtp = self.mtp.as_ref().expect("checked is_some");
                        if let Some((ldraft, llen)) = mtp.prompt_lookup.propose(
                            old_pos,
                            root_token,
                            Some(t1_tok),
                            lookup_k_max,
                        ) {
                            draft[..llen].copy_from_slice(&ldraft[..llen]);
                            drafted = llen;
                            used_lookup = true;
                            want_more = false;
                        } else {
                            want_more = k_sampled_fixed > 1;
                        }
                    } else {
                        want_more = k_sampled_fixed > 1;
                    }
                }
                (1usize, p0_pos)
            } else {
                let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
                if let Some(mtp) = &mut self.mtp {
                    mtp.prev_verify_done = None;
                    mtp.prev_phase_c_clean = false;
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                }
                (0usize, base_mtp_pos + 1)
            };

            let shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let use_shortlist = shortlist.is_some();

            for (step_i, raw_conf_slot) in raw_confs
                .iter_mut()
                .enumerate()
                .take(k_sampled_fixed)
                .skip(start_step)
            {
                if !want_more {
                    break;
                }
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                if step_i == 0 {
                    let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                    self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                    let pos_i32 = i32::try_from(cur_mtp_pos)?;
                    let sample_pos_i32 = i32::try_from(old_pos + step_i)?;
                    if let Some(mtp) = &mut self.mtp {
                        self.stream
                            .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                        self.stream.memcpy_htod(
                            &[sample_pos_i32, self.rope_delta],
                            &mut mtp.sample_pos_dev,
                        )?;
                    }
                } else if let Some(mtp) = &mut self.mtp {
                    self.ops.mtp_chain_step(
                        &self.stream,
                        &mtp.hyper_out,
                        &mut mtp.hyper_in.slice_mut(..hc_h),
                        &mtp.pending_t1_tok,
                        &mut self.scratch.token_ids.slice_mut(..1),
                        Some(&mut mtp.draft_tokens_dev),
                        &mut mtp.pos_dev,
                        Some(&mut mtp.sample_pos_dev),
                        hc_h,
                        (step_i > start_step).then_some(step_i - 1),
                        cur_mtp_pos,
                        old_pos + step_i,
                        self.rope_delta,
                    )?;
                }

                let mtp_key = (sparse_mtp, MtpHeadMode::FusedSampled, use_shortlist, false);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    captured_any_graph = true;
                    let label = format!(
                        "qwen4_mtp_draft_s{}_m{}_v{}_f0",
                        usize::from(mtp_key.0),
                        mtp_key.1.tag(),
                        usize::from(mtp_key.2)
                    );
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::FusedSampled,
                            shortlist,
                            true,
                            false,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }

                let t_step_start = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
                drafted = step_i + 1;

                if use_conf_adaptive_sampled && drafted < k_max {
                    let c_i = {
                        let mtp = self.mtp.as_mut().expect("checked is_some");
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                        self.stream.synchronize()?;
                        mtp.pending_t1_conf_host.as_slice()[0]
                    };
                    if synced_before_step
                        && !need_capture
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive
                            .observe_draft_step(t_step_start.elapsed().as_secs_f64() * 1e3);
                    }
                    synced_before_step = true;
                    synced_before_verify = true;
                    t_mark = Instant::now();
                    *raw_conf_slot = Some(c_i);
                    let mtp = self.mtp.as_ref().expect("checked is_some");
                    let p_i = mtp.adaptive.calibrate_sampled_conf(step_i, c_i);
                    survival = if step_i == 0 { p_i } else { survival * p_i };
                    want_more = mtp.adaptive.should_continue(drafted, survival, p_i, k_max);
                } else {
                    if use_conf_adaptive_sampled {
                        last_conf_unread = true;
                        t_mark = t_step_start;
                    }
                    synced_before_verify = false;
                    synced_before_step = false;
                    want_more = !use_conf_adaptive_sampled;
                }
            }

            (
                drafted,
                if used_lookup {
                    0
                } else {
                    drafted.saturating_sub(start_step)
                },
                post0_mtp_pos,
                synced_before_verify,
                t_mark,
                last_conf_unread,
            )
        } else {
            // Fallback sampled mode (no NVFP4 draft LM head): exact Gumbel-max coupled drafting.
            let k_sampled = if use_adaptive_sampled {
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .adaptive
                    .choose_sampled_k(k_max)
            } else {
                k_max
            };
            let mut cur_tok = root_token;
            let _ = self
                .mtp
                .as_mut()
                .expect("checked is_some")
                .pending_t1
                .take();
            let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
            if let Some(mtp) = &mut self.mtp {
                mtp.prev_verify_done = None;
                mtp.prev_phase_c_clean = false;
                self.stream
                    .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
            }
            let post0_mtp_pos = base_mtp_pos + 1;

            for (step_i, draft_slot) in draft.iter_mut().enumerate().take(k_sampled) {
                let cur_mtp_pos = post0_mtp_pos - 1 + step_i;
                let sparse_mtp = (cur_mtp_pos + 1) > self.config.indexer_budget;

                let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                self.stream.memcpy_htod(&[cur_tok], &mut tok_view)?;
                let pos_i32 = i32::try_from(cur_mtp_pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                }

                let mtp_key = (sparse_mtp, MtpHeadMode::FullLogits, false, false);
                let need_capture = !self
                    .mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .contains_key(&mtp_key);
                if need_capture {
                    let label = format!("qwen4_mtp_draft_s{}_m0_v0_f0", usize::from(mtp_key.0));
                    let stream = Arc::clone(&self.stream);
                    let graph = capture_graph(&stream, &label, || {
                        self.mtp_forward(
                            1,
                            true,
                            mtp_key.0,
                            true,
                            MtpHeadMode::FullLogits,
                            None,
                            true,
                            false,
                            false,
                        )
                    })
                    .with_context(|| format!("capturing {label}"))?;
                    self.mtp
                        .as_mut()
                        .expect("checked is_some")
                        .draft_graphs
                        .insert(mtp_key, graph);
                }
                let t_draft_step = Instant::now();
                self.mtp
                    .as_ref()
                    .expect("checked is_some")
                    .draft_graphs
                    .launch(&mtp_key)?;

                if step_i == 0
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }

                // Couple with target verify row `step_i` (target position `old_pos + step_i`).
                let next_draft = self.draw_from_logits(sampling, old_pos + step_i)?;
                if use_adaptive_sampled
                    && !need_capture
                    && let Some(mtp) = &mut self.mtp
                {
                    mtp.adaptive
                        .observe_draft_step(t_draft_step.elapsed().as_secs_f64() * 1e3);
                }
                *draft_slot = next_draft;

                if step_i + 1 < k_sampled
                    && let Some(mtp) = &mut self.mtp
                {
                    self.stream
                        .memcpy_dtod(&mtp.hyper_out, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                    cur_tok = next_draft;
                }
            }
            // `draw_from_logits` synchronized on the final sampled draft step, so `Instant::now()`
            // accurately anchors verify launch latency.
            (
                k_sampled,
                k_sampled,
                post0_mtp_pos,
                true,
                Instant::now(),
                false,
            )
        };

        // ------------------------------------------------------------------
        // Phase B: Target verify `w` tokens (`drafted + 1`, or `drafted + 2` with a 0-draft-step
        // top-2 secondary leaf attached to `branch_parent`) in ONE captured CUDA graph.
        // ------------------------------------------------------------------
        let tree_kv_ok = self.kv_mode == Qwen4KvMode::Fp8
            && self.config.num_attention_heads == self.config.num_key_value_heads * 8;
        let tree_enabled = self.verify.as_ref().is_some_and(|v| v.tree_enabled);
        let leaf_branch: Option<(usize, u32)> = if use_adaptive
            && !used_lookup
            && tree_enabled
            && tree_kv_ok
            && self.dflash2.is_none()
            && drafted < MAX_QWEN4_DRAFT
            && (old_pos + drafted + 2) <= self.config.indexer_budget
            && (old_pos + drafted + 2) <= self.capacity
        {
            let known_depths = drafted.saturating_sub(usize::from(last_conf_unread)).min(4);
            let rate = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .adaptive
                .stats()
                .global_tok_per_ms;
            let thresh = (rate * 0.25).clamp(0.15, 0.27);
            let mut best: Option<(usize, f64)> = None;
            for d in 0..known_depths {
                let score = surv_before[d] * f64::from(top2_confs[d]);
                if score >= thresh && best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((d, score));
                }
            }
            best.map(|(bp, _)| (bp, top2_toks[bp]))
        } else {
            None
        };

        let w = drafted + 1 + usize::from(leaf_branch.is_some());
        let bp_idx = leaf_branch.map_or(w - 2, |(bp, _)| bp);
        if !used_lookup
            && (is_greedy || use_fused_sampled)
            && let Some(mtp) = &mut self.mtp
        {
            let bp_dev = self.verify.as_mut().map(|v| &mut v.branch_parent_dev);
            let last_tok = (draft_steps_run > 0).then_some(&mtp.pending_t1_tok);
            self.ops.pack_mtp_verify_tokens(
                &self.stream,
                root_token,
                &mut mtp.draft_tokens_dev,
                last_tok,
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                bp_dev,
                old_pos,
                drafted,
                leaf_branch.map(|(_, tok)| tok),
                bp_idx,
            )?;
            self.stage_ple_single_from_dev(w, leaf_branch.map(|(bp, _)| bp))?;
        } else {
            let mut verify_tokens_init = [0u32; MAX_QWEN4_VERIFY];
            verify_tokens_init[0] = root_token;
            verify_tokens_init[1..=drafted].copy_from_slice(&draft[..drafted]);
            if let Some((_, leaf_tok)) = leaf_branch {
                verify_tokens_init[w - 1] = leaf_tok;
            }
            self.stage_ple_single(&verify_tokens_init[..w], leaf_branch.map(|(bp, _)| bp))?;
            let mut tok_view = self.scratch.token_ids.slice_mut(..w);
            self.stream
                .memcpy_htod(&verify_tokens_init[..w], &mut tok_view)?;
            let pos_i32 = i32::try_from(old_pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
            let bp_i32 = i32::try_from(bp_idx)?;
            if let Some(verify) = &mut self.verify {
                self.stream
                    .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
            }
        }

        // Wait for any overlapped previous-round `aux_stream` target-state commit before
        // Phase B verify reads target GDN/QSA/PLE state.
        self.wait_aux_commit()?;

        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = is_greedy;
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            captured_any_graph = true;
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        let use_gpu_accept = self.dflash2.is_none()
            && !used_lookup
            && leaf_branch.is_none()
            && (is_greedy || use_fused_sampled);
        let overlap_aux = self.linear.cublaslt.is_none();
        if use_gpu_accept {
            let captured_commit = self.ensure_commit_devslot_graph(overlap_aux)?;
            captured_any_graph |= captured_commit;
        }
        if !is_greedy {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        let t_verify_launch = if synced_before_verify {
            Instant::now()
        } else {
            t_verify_or_last_draft_start
        };
        if let Some(verify) = &self.verify {
            verify.ev_draft_end.record(&self.stream)?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut primary_accepted = 0usize;
        let mut leaf_won = false;
        let accepted: usize;
        let keep: usize;
        let slot: usize;
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        let mut tokens: Vec<u32>;
        let mut precommitted_devslot = false;
        let mut gpu_verify_ms: Option<f64> = None;

        if use_gpu_accept {
            {
                let verify = self.verify.as_mut().expect("verify runtime present");
                let mtp = self.mtp.as_mut().expect("checked is_some");
                let target_preds_ptr = if is_greedy {
                    verify.verify_preds.device_ptr(&self.stream).0
                } else {
                    verify.verify_sample_out.device_ptr(&self.stream).0
                };
                let last_conf_dev = ((is_greedy || use_fused_sampled) && last_conf_unread)
                    .then_some(&mtp.pending_t1_conf);
                self.ops.spec_accept(
                    &self.stream,
                    root_token,
                    &mtp.draft_tokens_dev,
                    target_preds_ptr,
                    last_conf_dev,
                    drafted,
                    old_pos,
                    post0_mtp_pos,
                    self.rope_delta,
                    self.ple_hist_host,
                    &mut verify.slot_dev,
                    &mut verify.ple_hist_dev,
                    &mut self.scratch.token_ids,
                    Some(&mut mtp.pos_dev),
                    use_fused_sampled.then_some(&mut mtp.sample_pos_dev),
                    &mut verify.accept_out_dev,
                )?;
                verify.ev_verify_end.record(&self.stream)?;
                if overlap_aux {
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    verify.commit_devslot_graphs.launch(&true)?;
                    verify.commit_done_event.record(&self.aux_stream)?;
                    verify.aux_commit_pending = true;
                    precommitted_devslot = true;
                }
                verify
                    .accept_out_host
                    .copy_from_device(&self.stream, &verify.accept_out_dev)?;
            }
            self.stream.synchronize()?;

            let (acc, kp, last_conf_bits) = {
                let verify = self.verify.as_ref().expect("verify runtime present");
                let s = verify.accept_out_host.as_slice();
                let acc = s[0] as usize;
                let kp = s[1] as usize;
                tokens = Vec::with_capacity(kp);
                tokens.extend_from_slice(&s[2..2 + kp]);
                (acc, kp, s[10])
            };
            primary_accepted = acc;
            accepted = acc;
            keep = kp;
            slot = acc;
            verify_tokens[0] = root_token;
            verify_tokens[1..keep].copy_from_slice(&tokens[..accepted]);
            for &t in &verify_tokens[..keep] {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }
            if (is_greedy || use_fused_sampled) && last_conf_unread && drafted > 0 {
                raw_confs[drafted - 1] = Some(f32::from_bits(last_conf_bits));
            }
            if !captured_any_graph && let Some(verify) = &mut self.verify {
                if let Ok(v_ms) = verify.ev_draft_end.elapsed_ms(&verify.ev_verify_end) {
                    let v_ms_f = f64::from(v_ms);
                    if v_ms_f > 0.05 {
                        gpu_verify_ms = Some(v_ms_f);
                    }
                }
                if verify.ev_phc_valid {
                    if let Ok(c_ms) = verify.ev_phc_start.elapsed_ms(&verify.ev_phc_end)
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive.observe_phase_c(f64::from(c_ms));
                    }
                    if draft_steps_run > 0
                        && !synced_before_verify
                        && let Ok(d_ms) = verify.ev_phc_end.elapsed_ms(&verify.ev_draft_end)
                        && let Some(mtp) = &mut self.mtp
                    {
                        mtp.adaptive
                            .observe_draft_step(f64::from(d_ms) / (draft_steps_run as f64));
                    }
                }
                verify.ev_phc_valid = false;
            } else if let Some(verify) = &mut self.verify {
                verify.ev_phc_valid = false;
            }
        } else {
            let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
            if is_greedy {
                if !used_lookup && let Some(mtp) = &mut self.mtp {
                    mtp.draft_tokens_host
                        .copy_from_device(&self.stream, &mtp.draft_tokens_dev.slice(..drafted))?;
                    if last_conf_unread {
                        mtp.pending_t1_conf_host
                            .copy_from_device(&self.stream, &mtp.pending_t1_conf)?;
                    }
                }
                let verify = self.verify.as_mut().expect("verify runtime present");
                verify
                    .verify_preds_host
                    .copy_from_device(&self.stream, &verify.verify_preds.slice(..w))?;
                self.stream.synchronize()?;
                target_preds[..w].copy_from_slice(&verify.verify_preds_host.as_slice()[..w]);
                if !used_lookup && let Some(mtp) = &self.mtp {
                    draft[..drafted].copy_from_slice(&mtp.draft_tokens_host.as_slice()[..drafted]);
                    if last_conf_unread {
                        raw_confs[drafted - 1] = Some(mtp.pending_t1_conf_host.as_slice()[0]);
                    }
                }
            } else {
                if !used_lookup
                    && use_fused_sampled
                    && let Some(mtp) = &mut self.mtp
                {
                    mtp.draft_tokens_host
                        .copy_from_device(&self.stream, &mtp.draft_tokens_dev.slice(..drafted))?;
                }
                let verify = self.verify.as_mut().expect("verify runtime present");
                verify
                    .verify_sample_host
                    .copy_from_device(&self.stream, &verify.verify_sample_out.slice(..w))?;
                self.stream.synchronize()?;
                let raw = verify.verify_sample_host.as_slice();
                for r in 0..w {
                    target_preds[r] = u32::try_from(raw[r])?;
                }
                if !used_lookup
                    && use_fused_sampled
                    && let Some(mtp) = &self.mtp
                {
                    draft[..drafted].copy_from_slice(&mtp.draft_tokens_host.as_slice()[..drafted]);
                }
            }
            if let Some(verify) = &mut self.verify {
                verify.ev_phc_valid = false;
            }

            while primary_accepted < drafted
                && target_preds[primary_accepted] == draft[primary_accepted]
            {
                primary_accepted += 1;
            }
            leaf_won = leaf_branch.is_some_and(|(bp, leaf_tok)| {
                primary_accepted == bp && target_preds[bp] == leaf_tok
            });
            if let Some(verify) = &mut self.verify
                && leaf_branch.is_some()
            {
                verify.tree_branched_rounds += 1;
                if leaf_won {
                    verify.tree_leaf_wins += 1;
                }
            }

            if let Some((bp, leaf_tok)) = leaf_branch
                && leaf_won
            {
                let leaf_row = w - 1;
                let k_leaf = bp + 2;
                verify_tokens[0] = root_token;
                verify_tokens[1..=bp].copy_from_slice(&draft[..bp]);
                verify_tokens[bp + 1] = leaf_tok;
                tokens = Vec::with_capacity(k_leaf);
                tokens.extend_from_slice(&draft[..bp]);
                tokens.push(leaf_tok);
                tokens.push(target_preds[leaf_row]);
                accepted = bp + 1;
                keep = k_leaf;
                slot = k_leaf - 1;
            } else {
                let k_lin = primary_accepted + 1;
                verify_tokens[0] = root_token;
                verify_tokens[1..=drafted].copy_from_slice(&draft[..drafted]);
                tokens = Vec::with_capacity(k_lin);
                tokens.extend_from_slice(&draft[..primary_accepted]);
                tokens.push(target_preds[primary_accepted]);
                accepted = primary_accepted;
                keep = k_lin;
                slot = k_lin - 1;
            }
        }
        let t_after_verify = Instant::now();

        let verify_ms_clean = if (use_adaptive || use_adaptive_sampled) && !captured_any_graph {
            if let Some(v_ms) = gpu_verify_ms {
                Some(v_ms)
            } else {
                let elapsed_ms = t_after_verify
                    .saturating_duration_since(t_verify_launch)
                    .as_secs_f64()
                    * 1e3;
                let raw_v = if synced_before_verify {
                    elapsed_ms
                } else {
                    let est_d = self
                        .mtp
                        .as_ref()
                        .expect("checked is_some")
                        .adaptive
                        .estimated_draft_ms();
                    let unsynced = if use_fused_sampled {
                        draft_steps_run.max(1) as f64
                    } else {
                        1.0
                    };
                    elapsed_ms - unsynced * est_d
                };
                (raw_v > 0.05).then_some(raw_v)
            }
        } else {
            None
        };

        if used_lookup {
            if let Some(mtp) = &mut self.mtp {
                mtp.prompt_lookup.record_lookup_round(drafted, accepted);
            }
        } else if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.record_mtp_round();
            if use_adaptive {
                // Keep linear timing model unbiased when a secondary leaf adds 1 extra verify row.
                let lin_verify_ms = if leaf_branch.is_some() {
                    None
                } else {
                    verify_ms_clean
                };
                mtp.adaptive.record_round(
                    drafted,
                    primary_accepted,
                    &raw_confs[..drafted],
                    lin_verify_ms,
                    sparse_verify,
                );
            } else if use_adaptive_sampled {
                if use_fused_sampled && raw_confs[..drafted].iter().any(Option::is_some) {
                    mtp.adaptive.record_sampled_round_conf(
                        drafted,
                        primary_accepted,
                        &raw_confs[..drafted],
                        verify_ms_clean,
                        sparse_verify,
                    );
                } else {
                    mtp.adaptive.record_sampled_round(
                        drafted,
                        primary_accepted,
                        verify_ms_clean,
                        sparse_verify,
                    );
                }
            }
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        if leaf_won
            && let Some((bp, _)) = leaf_branch
            && let Some(mtp) = &mut self.mtp
        {
            let leaf_row = w - 1;
            let (mut lo, hi) = mtp.verify_hyper.split_at_mut(leaf_row * hc_h);
            self.stream.memcpy_dtod(
                &hi.slice(..hc_h),
                &mut lo.slice_mut((bp + 1) * hc_h..(bp + 2) * hc_h),
            )?;
        }

        // Fuse post-verify MTP sync + next-round `T1` proposal while overlapping target state
        // commit on `aux_stream` (greedy and fused-sampled modes with remaining capacity).
        let can_fuse_next_t1 = (is_greedy || use_fused_sampled)
            && self.dflash2.is_none()
            && (old_pos + keep) < self.capacity
            && (post0_mtp_pos + keep) <= self.capacity;
        if can_fuse_next_t1 {
            let had_commit_graph = precommitted_devslot
                || (!leaf_won
                    && self
                        .verify
                        .as_ref()
                        .expect("verify runtime present")
                        .commit_graphs
                        .contains_key(&(slot, overlap_aux)));
            if !precommitted_devslot && overlap_aux {
                self.fork_event.record(&self.stream)?;
                self.aux_stream.wait(&self.fork_event)?;
            }
            self.pos = old_pos + keep;

            if let Some(mtp) = &mut self.mtp {
                mtp.note_emitted_tokens(&tokens, vocab);
            }
            let next_shortlist = self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .active_shortlist(vocab);
            let next_use_shortlist = next_shortlist.is_some();
            let cur_mtp_pos = post0_mtp_pos;
            let sparse_mtp = (cur_mtp_pos + keep) > self.config.indexer_budget;
            let next_head_mode = if is_greedy {
                MtpHeadMode::Greedy
            } else {
                MtpHeadMode::FusedSampled
            };
            if !use_gpu_accept {
                let mut tok_view = self.scratch.token_ids.slice_mut(..keep);
                self.stream.memcpy_htod(&tokens, &mut tok_view)?;
                let pos_i32 = i32::try_from(cur_mtp_pos)?;
                let next_sample_pos_i32 = i32::try_from(self.pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                    if use_fused_sampled {
                        self.stream.memcpy_htod(
                            &[next_sample_pos_i32, self.rope_delta],
                            &mut mtp.sample_pos_dev,
                        )?;
                    }
                }
            }
            let fkey = (keep, sparse_mtp, next_head_mode, next_use_shortlist);
            let need_fused_capture = !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .fused_graphs
                .contains_key(&fkey);
            if need_fused_capture {
                let label = format!(
                    "qwen4_mtp_fused_r{keep}_s{}_m{}_v{}",
                    usize::from(sparse_mtp),
                    next_head_mode.tag(),
                    usize::from(next_use_shortlist)
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        keep,
                        true,
                        sparse_mtp,
                        true,
                        next_head_mode,
                        next_shortlist,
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
            if let Some(verify) = &self.verify {
                verify.ev_phc_start.record(&self.stream)?;
            }
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .fused_graphs
                .launch(&fkey)?;
            if let Some(verify) = &mut self.verify {
                verify.ev_phc_end.record(&self.stream)?;
                verify.ev_phc_valid = !need_fused_capture && had_commit_graph;
            }
            if let Some(mtp) = &mut self.mtp {
                mtp.pos = cur_mtp_pos + keep;
                mtp.pending_t1 = Some(PendingMtpT1 {
                    pos: self.pos,
                    root_token: tokens[keep - 1],
                    greedy_only: is_greedy,
                    sampled_for: (!is_greedy).then_some(sampling),
                });
                mtp.prev_verify_done = Some(t_after_verify);
                mtp.prev_phase_c_clean = had_commit_graph && !need_fused_capture;
            }
            if !precommitted_devslot {
                if use_gpu_accept {
                    self.verify
                        .as_ref()
                        .expect("verify runtime present")
                        .commit_devslot_graphs
                        .launch(&false)?;
                } else if leaf_won && let Some((bp, _)) = leaf_branch {
                    self.commit_verify_leaf(
                        bp,
                        w - 1,
                        old_pos,
                        &verify_tokens[..keep],
                        overlap_aux,
                    )?;
                } else {
                    self.commit_verify_slot(slot, &verify_tokens[..keep], overlap_aux)?;
                }
                if overlap_aux && !use_gpu_accept {
                    let verify = self.verify.as_mut().expect("verify runtime present");
                    verify.commit_done_event.record(&self.aux_stream)?;
                    verify.aux_commit_pending = true;
                }
            }
        } else {
            if precommitted_devslot {
                self.wait_aux_commit()?;
            } else if use_gpu_accept {
                self.verify
                    .as_ref()
                    .expect("verify runtime present")
                    .commit_devslot_graphs
                    .launch(&false)?;
            } else if leaf_won && let Some((bp, _)) = leaf_branch {
                self.commit_verify_leaf(bp, w - 1, old_pos, &verify_tokens[..keep], false)?;
            } else {
                self.commit_verify_slot(slot, &verify_tokens[..keep], false)?;
            }
            if let Some(dflash2) = &mut self.dflash2 {
                dflash2.commit_verify_taps(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    keep,
                    old_pos,
                    false,
                )?;
                dflash2.note_tokens(&self.stream, &self.weights.lm_head, &[tokens[keep - 1]])?;
            }
            self.pos = old_pos + keep;

            // Synchronize MTP state cleanly with real target hidden states.
            if let Some(mtp) = &mut self.mtp {
                mtp.note_emitted_tokens(&tokens, vocab);
                mtp.prev_verify_done = None;
                mtp.prev_phase_c_clean = false;
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                    &mut mtp.last_target_hyper,
                )?;
                self.stream
                    .memcpy_dtod(&mtp.idx_tail_post0, &mut mtp.state.idx_tail)?;
                mtp.pos = post0_mtp_pos;
                if keep > 1 {
                    let sync_rows = keep - 1;
                    self.stream.memcpy_dtod(
                        &mtp.verify_hyper.slice(..sync_rows * hc_h),
                        &mut mtp.hyper_in.slice_mut(..sync_rows * hc_h),
                    )?;
                }
            }
            if keep > 1 {
                self.mtp_sync_from_hyper_in(&verify_tokens[1..keep])?;
            }
        }

        Ok(SpecStepResult {
            tokens,
            drafted: drafted + usize::from(leaf_branch.is_some()),
            accepted,
        })
    }

    /// Runs one external DFlash 2 speculative decode round, drafting `draft_steps` tokens
    /// (`1..=7`) in a single captured 8-row block pass and verifying all `draft_steps + 1`
    /// tokens in one captured target verify pass with exact Gumbel-max coupled sampling.
    ///
    /// # Errors
    ///
    /// Returns an error if sequence capacity is exceeded or any CUDA kernel/graph fails.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps DFlash 2 draft, target verify, and KV/hybrid-state commit explicit"
    )]
    pub fn spec_step_dflash2(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        self.wait_aux_commit()?;
        if self.dflash2.as_ref().is_some_and(|d| d.weights.is_dmtp()) {
            return self.spec_step_dmtp(root_token, draft_steps, sampling);
        }
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );

        let k = draft_steps
            .min(MAX_QWEN4_DFLASH2_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 || self.dflash2.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }

        let w = k + 1;
        self.ensure_active_mapped((self.pos + w).min(self.capacity))?;
        let old_pos = self.pos;

        // ------------------------------------------------------------------
        // Phase A + B: Launch DFlash 2 draft graph, pack verify tokens on GPU,
        // and launch target verify graph back-to-back with ZERO mid-round sync.
        // ------------------------------------------------------------------
        {
            let dflash2 = self.dflash2.as_mut().expect("checked is_some");
            dflash2.draft_round_async(
                &self.stream,
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.weights.embed,
                &self.weights.lm_head,
                old_pos,
                root_token,
                k,
                sampling,
            )?;
            self.ops.pack_verify_tokens(
                &self.stream,
                root_token,
                dflash2.draft_ids(),
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                old_pos,
                k,
            )?;
        }
        self.stage_ple_single_from_dev(w, None)?;

        let bp_i32 = i32::try_from(w - 2)?;
        if let Some(verify) = &mut self.verify {
            self.stream
                .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
        }
        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = sampling.is_greedy();
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        if !sampling.is_greedy() {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut raw_draft = [0i32; MAX_QWEN4_DFLASH2_DRAFT];
        let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
        if sampling.is_greedy() {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let verify = self.verify.as_ref().expect("verify runtime present");
            self.stream
                .memcpy_dtoh(&dflash2.draft_ids().slice(..k), &mut raw_draft[..k])?;
            self.stream
                .memcpy_dtoh(&verify.verify_preds.slice(..w), &mut target_preds[..w])?;
            self.stream.synchronize()?;
        } else {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let verify = self.verify.as_mut().expect("verify runtime present");
            let mut raw = [0i32; MAX_QWEN4_VERIFY];
            self.stream
                .memcpy_dtoh(&dflash2.draft_ids().slice(..k), &mut raw_draft[..k])?;
            self.stream
                .memcpy_dtoh(&verify.verify_sample_out.slice(..w), &mut raw[..w])?;
            self.stream.synchronize()?;
            for r in 0..w {
                target_preds[r] = u32::try_from(raw[r])?;
            }
        }

        let mut draft = [0u32; MAX_QWEN4_DFLASH2_DRAFT];
        for (dst, &src) in draft.iter_mut().zip(&raw_draft[..k]) {
            *dst = u32::try_from(src)?;
        }
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        verify_tokens[0] = root_token;
        verify_tokens[1..w].copy_from_slice(&draft[..k]);

        // ------------------------------------------------------------------
        // Phase C: Exact acceptance check, target commit, & DFlash 2 KV commit
        // ------------------------------------------------------------------
        let mut accepted = 0usize;
        while accepted < k && target_preds[accepted] == draft[accepted] {
            accepted += 1;
        }
        let keep = accepted + 1;
        let slot = keep - 1;

        // Overlap target GDN/QSA/PLE state commit (`aux_stream`) with DFlash 2 KV tap commit
        // (`self.stream`) — their buffers are completely disjoint.
        self.fork_event.record(&self.stream)?;
        self.aux_stream.wait(&self.fork_event)?;
        self.commit_verify_slot(slot, &verify_tokens[..keep], true)?;
        self.join_event.record(&self.aux_stream)?;
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.commit_verify_taps(
                &self.stream,
                &self.linear,
                &self.ops,
                keep,
                old_pos,
                false,
            )?;
            dflash2.note_tokens(
                &self.stream,
                &self.weights.lm_head,
                &[target_preds[accepted]],
            )?;
        }
        self.stream.wait(&self.join_event)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        self.pos = old_pos + keep;

        let mut tokens = Vec::with_capacity(keep);
        tokens.extend_from_slice(&draft[..accepted]);
        tokens.push(target_preds[accepted]);
        Ok(SpecStepResult {
            tokens,
            drafted: k,
            accepted,
        })
    }

    /// Runs one DMTP speculative decode round: native MTP proposes `T1` (+ `h_mtp` + exact
    /// full-vocab `T1` confidence), DMTP drafts continuation tokens conditioned on `(T1, h_mtp)`
    /// (skipped on very low-confidence `T1` rounds), and target verifies the throughput-optimal
    /// width `w` in `{2, 4, 6, 8}` (capped at `k + 1`).
    #[expect(
        clippy::too_many_lines,
        reason = "keeps MTP T1, adaptive DMTP continuation, target verify, and dual commit explicit"
    )]
    fn spec_step_dmtp(
        &mut self,
        root_token: u32,
        draft_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<SpecStepResult> {
        ensure!(
            self.pos < self.capacity,
            "sequence position {} reached capacity {}",
            self.pos,
            self.capacity
        );
        let k = draft_steps
            .min(MAX_QWEN4_DFLASH2_DRAFT)
            .min(self.capacity.saturating_sub(self.pos + 1));
        if k == 0 || self.dflash2.is_none() || self.mtp.is_none() || self.pos == 0 {
            let tok = self.step_sampled(root_token, sampling)?;
            return Ok(SpecStepResult {
                tokens: vec![tok],
                drafted: 0,
                accepted: 0,
            });
        }
        if k == 1 {
            if self.mtp.as_ref().is_some_and(|m| m.pending_t1.is_some()) {
                let tok = self.step_sampled(root_token, sampling)?;
                return Ok(SpecStepResult {
                    tokens: vec![tok],
                    drafted: 0,
                    accepted: 0,
                });
            }
            return self.spec_step(root_token, 1, sampling);
        }

        let max_tail = (k - 1).min(DFLASH2_BLOCK - 2);
        let max_w = max_tail + 2;
        self.ensure_active_mapped((self.pos + max_w).min(self.capacity))?;
        let hc_h = self.config.hc_hidden_size();
        let old_pos = self.pos;

        // ------------------------------------------------------------------
        // Phase A1: Native MTP proposes T1 + h_mtp (+ full-vocab T1 confidence).
        // After round 0, the previous round's fused post-verify MTP pass has
        // already computed `(pending_t1_tok, pending_t1_conf, last_h_mtp)` and
        // advanced `mtp.pos`, so Phase A1 is 0 kernels on steady-state rounds.
        // ------------------------------------------------------------------
        let pending = self
            .mtp
            .as_mut()
            .expect("checked is_some")
            .pending_t1
            .take();
        if let Some(p) = pending
            && p.pos == old_pos
            && p.root_token == root_token
        {
            if !sampling.is_greedy() {
                if p.greedy_only {
                    let h_mtp = &self.mtp.as_ref().expect("checked is_some").last_h_mtp;
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [DenseProj::new(
                            &self.weights.lm_head,
                            h_mtp,
                            &mut self.scratch.logits,
                        )],
                        1,
                        &mut self.fp8_scratch,
                    )?;
                }
                let t1_sampled = self.draw_from_logits(sampling, old_pos)?;
                let mtp = self.mtp.as_mut().expect("checked is_some");
                self.stream
                    .memcpy_htod(&[t1_sampled], &mut mtp.pending_t1_tok)?;
            }
        } else {
            let base_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
            {
                let mut tok_view = self.scratch.token_ids.slice_mut(..1);
                self.stream.memcpy_htod(&[root_token], &mut tok_view)?;
                let pos_i32 = i32::try_from(base_mtp_pos)?;
                if let Some(mtp) = &mut self.mtp {
                    self.stream
                        .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
                    self.stream
                        .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
                }
            }
            let sparse_mtp = (base_mtp_pos + 1) > self.config.indexer_budget;
            let dmtp_head_mode = if sampling.is_greedy() {
                MtpHeadMode::Greedy
            } else {
                MtpHeadMode::FullLogits
            };
            let mtp_key = (sparse_mtp, dmtp_head_mode, false, false);
            let need_mtp_capture = !self
                .mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .contains_key(&mtp_key);
            if need_mtp_capture {
                let label = format!(
                    "qwen4_mtp_draft_s{}_m{}_v0_f0",
                    usize::from(mtp_key.0),
                    mtp_key.1.tag()
                );
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        1, true, mtp_key.0, true, mtp_key.1, None, true, false, false,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("checked is_some")
                    .draft_graphs
                    .insert(mtp_key, graph);
            }
            self.mtp
                .as_ref()
                .expect("checked is_some")
                .draft_graphs
                .launch(&mtp_key)?;
            self.mtp.as_mut().expect("checked is_some").pos = base_mtp_pos + 1;
            if !sampling.is_greedy() {
                // Coupled Gumbel-max sample for T1 at target verify row 0 (`old_pos`).
                let t1_sampled = self.draw_from_logits(sampling, old_pos)?;
                let mtp = self.mtp.as_mut().expect("checked is_some");
                self.stream
                    .memcpy_htod(&[t1_sampled], &mut mtp.pending_t1_tok)?;
            }
        }

        // ------------------------------------------------------------------
        // Phase A2 + B: Confidence-adaptive DMTP continuation + target verify.
        // ------------------------------------------------------------------
        let use_adaptive = sampling.is_greedy() && max_w >= 4 && self.has_mtp_conf();
        let mut t1_conf = 1.0_f32;
        if use_adaptive {
            let mut c_host = [1.0_f32; 1];
            let mtp = self.mtp.as_ref().expect("checked is_some");
            self.stream.memcpy_dtoh(&mtp.pending_t1_conf, &mut c_host)?;
            self.stream.synchronize()?;
            t1_conf = c_host[0];
        }

        let skip_dmtp = use_adaptive && t1_conf < 0.22;
        let (w, active_tail, active_draft) = if skip_dmtp {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            self.ops.pack_dmtp_verify_tokens(
                &self.stream,
                root_token,
                &mtp.pending_t1_tok,
                dflash2.draft_ids(),
                &mut self.scratch.token_ids,
                &mut self.scratch.pos_dev,
                old_pos,
                0,
            )?;
            (2usize, 0usize, 1usize)
        } else {
            {
                let mtp = self.mtp.as_ref().expect("checked is_some");
                let dflash2 = self.dflash2.as_mut().expect("checked is_some");
                dflash2.draft_dmtp_round_async(
                    &self.stream,
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.weights.embed,
                    &self.weights.lm_head,
                    old_pos,
                    root_token,
                    &mtp.pending_t1_tok,
                    &mtp.last_h_mtp,
                    max_tail,
                    sampling,
                )?;
            }
            let chosen_w = if use_adaptive {
                let mut tail_conf = [0.0_f32; DFLASH2_BLOCK - 2];
                let dflash2 = self.dflash2.as_ref().expect("checked is_some");
                self.stream.memcpy_dtoh(
                    &dflash2.confidence().slice(..max_tail),
                    &mut tail_conf[..max_tail],
                )?;
                self.stream.synchronize()?;
                choose_dmtp_verify_width(max_w, t1_conf, &tail_conf[..max_tail])
            } else {
                max_w
            };
            let active_tail = chosen_w - 2;
            let active_draft = chosen_w - 1;
            {
                let dflash2 = self.dflash2.as_ref().expect("checked is_some");
                let t1_dev = dflash2.dmtp_t1_dev().expect("DMTP scratch present");
                self.ops.pack_dmtp_verify_tokens(
                    &self.stream,
                    root_token,
                    t1_dev,
                    dflash2.draft_ids(),
                    &mut self.scratch.token_ids,
                    &mut self.scratch.pos_dev,
                    old_pos,
                    active_tail,
                )?;
            }
            (chosen_w, active_tail, active_draft)
        };
        self.stage_ple_single_from_dev(w, None)?;

        let bp_i32 = i32::try_from(w - 2)?;
        if let Some(verify) = &mut self.verify {
            self.stream
                .memcpy_htod(&[bp_i32], &mut verify.branch_parent_dev)?;
        }
        let sparse_verify = (old_pos + w) > self.config.indexer_budget;
        let fused_argmax = sampling.is_greedy();
        let vkey = (w, sparse_verify, fused_argmax);
        let need_vcapture = !self
            .verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .contains_key(&vkey);
        if need_vcapture {
            let label = format!("qwen4_verify_w{w}_{sparse_verify}_{fused_argmax}");
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.forward_verify(w, sparse_verify, fused_argmax)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.verify
                .as_mut()
                .expect("verify runtime present")
                .verify_graphs
                .insert(vkey, graph);
        }
        if !sampling.is_greedy() {
            let mut pairs = [(sampling, 0usize); MAX_QWEN4_VERIFY];
            for (r, slot_pair) in pairs.iter_mut().enumerate().take(w) {
                *slot_pair = (sampling, old_pos + r);
            }
            self.sample_bufs.upload(&self.stream, &pairs[..w])?;
        }
        self.verify
            .as_ref()
            .expect("verify runtime present")
            .verify_graphs
            .launch(&vkey)?;

        let mut t1_host = [0u32; 1];
        let mut raw_tail = [0i32; MAX_QWEN4_DFLASH2_DRAFT];
        let mut target_preds = [0u32; MAX_QWEN4_VERIFY];
        if sampling.is_greedy() {
            let mtp = self.mtp.as_ref().expect("checked is_some");
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let t1_dev = if skip_dmtp {
                &mtp.pending_t1_tok
            } else {
                dflash2.dmtp_t1_dev().expect("DMTP scratch present")
            };
            let verify = self.verify.as_ref().expect("verify runtime present");
            self.stream.memcpy_dtoh(t1_dev, &mut t1_host)?;
            if active_tail > 0 {
                self.stream.memcpy_dtoh(
                    &dflash2.draft_ids().slice(..active_tail),
                    &mut raw_tail[..active_tail],
                )?;
            }
            self.stream
                .memcpy_dtoh(&verify.verify_preds.slice(..w), &mut target_preds[..w])?;
            self.stream.synchronize()?;
        } else {
            let dflash2 = self.dflash2.as_ref().expect("checked is_some");
            let t1_dev = dflash2.dmtp_t1_dev().expect("DMTP scratch present");
            let verify = self.verify.as_mut().expect("verify runtime present");
            let mut raw = [0i32; MAX_QWEN4_VERIFY];
            self.stream.memcpy_dtoh(t1_dev, &mut t1_host)?;
            if active_tail > 0 {
                self.stream.memcpy_dtoh(
                    &dflash2.draft_ids().slice(..active_tail),
                    &mut raw_tail[..active_tail],
                )?;
            }
            self.stream
                .memcpy_dtoh(&verify.verify_sample_out.slice(..w), &mut raw[..w])?;
            self.stream.synchronize()?;
            for r in 0..w {
                target_preds[r] = u32::try_from(raw[r])?;
            }
        }

        let mut draft = [0u32; MAX_QWEN4_DFLASH2_DRAFT];
        draft[0] = t1_host[0];
        for (dst, &src) in draft[1..active_draft]
            .iter_mut()
            .zip(&raw_tail[..active_tail])
        {
            *dst = u32::try_from(src)?;
        }
        let mut verify_tokens = [0u32; MAX_QWEN4_VERIFY];
        verify_tokens[0] = root_token;
        verify_tokens[1..w].copy_from_slice(&draft[..active_draft]);

        // ------------------------------------------------------------------
        // Phase C: Exact acceptance check, overlapped target + DMTP commit on
        // `aux_stream`, and fused MTP sync + next-round `T1` proposal on `stream`.
        // ------------------------------------------------------------------
        let mut accepted = 0usize;
        while accepted < active_draft && target_preds[accepted] == draft[accepted] {
            accepted += 1;
        }
        let keep = accepted + 1;
        let slot = keep - 1;

        let mut tokens = Vec::with_capacity(keep);
        tokens.extend_from_slice(&draft[..accepted]);
        tokens.push(target_preds[accepted]);

        let overlap_aux = self.linear.cublaslt.is_none();
        if overlap_aux {
            self.fork_event.record(&self.stream)?;
            self.aux_stream.wait(&self.fork_event)?;
        }
        self.commit_verify_slot(slot, &verify_tokens[..keep], overlap_aux)?;
        if let Some(dflash2) = &mut self.dflash2 {
            let commit_stream = if overlap_aux {
                &self.aux_stream
            } else {
                &self.stream
            };
            dflash2.commit_verify_taps(
                commit_stream,
                &self.linear,
                &self.ops,
                keep,
                old_pos,
                overlap_aux,
            )?;
        }
        if overlap_aux {
            self.join_event.record(&self.aux_stream)?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.prompt_lookup.observe_slice(&verify_tokens[..keep]);
        }
        self.pos = old_pos + keep;

        // Simultaneously fuse MTP KV sync (`verify_hyper[..keep-1], draft[..accepted]`) + next
        // round's `T1` proposal (`verify_hyper[slot], bonus`) into one captured `keep`-row graph!
        let cur_mtp_pos = self.mtp.as_ref().expect("checked is_some").pos;
        let sparse_mtp = (cur_mtp_pos + keep) > self.config.indexer_budget;
        let mtp_greedy = sampling.is_greedy();
        {
            let mut tok_view = self.scratch.token_ids.slice_mut(..keep);
            self.stream.memcpy_htod(&tokens, &mut tok_view)?;
            let pos_i32 = i32::try_from(cur_mtp_pos)?;
            if let Some(mtp) = &mut self.mtp {
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                    &mut mtp.last_target_hyper,
                )?;
                self.stream.memcpy_dtod(
                    &mtp.verify_hyper.slice(..keep * hc_h),
                    &mut mtp.hyper_in.slice_mut(..keep * hc_h),
                )?;
                self.stream
                    .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
            }
        }
        let dmtp_fused_mode = if mtp_greedy {
            MtpHeadMode::Greedy
        } else {
            MtpHeadMode::FullLogits
        };
        let fkey = (keep, sparse_mtp, dmtp_fused_mode, false);
        let need_fused_capture = !self
            .mtp
            .as_ref()
            .expect("checked is_some")
            .fused_graphs
            .contains_key(&fkey);
        if need_fused_capture {
            let label = format!(
                "qwen4_mtp_fused_r{keep}_s{}_m{}_v0",
                usize::from(sparse_mtp),
                dmtp_fused_mode.tag()
            );
            let stream = Arc::clone(&self.stream);
            let graph = capture_graph(&stream, &label, || {
                self.mtp_forward(
                    keep,
                    true,
                    sparse_mtp,
                    true,
                    dmtp_fused_mode,
                    None,
                    false,
                    false,
                    false,
                )
            })
            .with_context(|| format!("capturing {label}"))?;
            self.mtp
                .as_mut()
                .expect("checked is_some")
                .fused_graphs
                .insert(fkey, graph);
        }
        self.mtp
            .as_ref()
            .expect("checked is_some")
            .fused_graphs
            .launch(&fkey)?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos = cur_mtp_pos + keep;
            mtp.pending_t1 = Some(PendingMtpT1 {
                pos: self.pos,
                root_token: tokens[keep - 1],
                greedy_only: mtp_greedy,
                sampled_for: None,
            });
        }

        if overlap_aux {
            self.stream.wait(&self.join_event)?;
        }
        if let Some(dflash2) = &mut self.dflash2 {
            dflash2.note_tokens(&self.stream, &self.weights.lm_head, &tokens)?;
        }

        Ok(SpecStepResult {
            tokens,
            drafted: active_draft,
            accepted,
        })
    }

    fn ensure_commit_ptr_tables(&mut self, use_aux: bool) -> anyhow::Result<()> {
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let layers = &mut self.layers;
        let ple_states = &mut self.ple_states;
        let gdn_conv_hist = &verify.gdn_conv_hist;
        let gdn_rec_k = &verify.gdn_rec_k;
        let gdn_rec_v = &verify.gdn_rec_v;
        let gdn_rec_db = &verify.gdn_rec_db;
        let qsa_idx_tail_hist = &verify.qsa_idx_tail_hist;
        let ple_conv_hist = &verify.ple_conv_hist;

        if verify.gdn_commit_ptrs.is_none() && !gdn_rec_k.is_empty() {
            let mut ptrs = Vec::with_capacity(gdn_rec_k.len() * 6);
            let mut gdn_idx = 0usize;
            for state in layers.iter_mut() {
                if let LayerState::Linear(g) = state {
                    ptrs.push(gdn_rec_k[gdn_idx].device_ptr(stream).0);
                    ptrs.push(gdn_rec_v[gdn_idx].device_ptr(stream).0);
                    ptrs.push(gdn_rec_db[gdn_idx].device_ptr(stream).0);
                    ptrs.push(g.recurrent.device_ptr_mut(stream));
                    ptrs.push(gdn_conv_hist[gdn_idx].device_ptr(stream).0);
                    ptrs.push(g.conv.device_ptr_mut(stream).0);
                    gdn_idx += 1;
                }
            }
            verify.gdn_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
        }
        if verify.qsa_commit_ptrs.is_none() && !qsa_idx_tail_hist.is_empty() {
            let mut ptrs = Vec::with_capacity(qsa_idx_tail_hist.len() * 2);
            let mut qsa_idx = 0usize;
            for state in layers.iter_mut() {
                if let LayerState::Full(q) = state {
                    ptrs.push(qsa_idx_tail_hist[qsa_idx].device_ptr(stream).0);
                    ptrs.push(q.idx_tail.device_ptr_mut(stream).0);
                    qsa_idx += 1;
                }
            }
            verify.qsa_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
        }
        if verify.ple_commit_ptrs.is_none()
            && let Some(ple_hist) = ple_conv_hist
        {
            let mut ptrs = Vec::new();
            let mut count = 0usize;
            for ple in ple_states.iter_mut().flatten() {
                ptrs.push(ple_hist.device_ptr(stream).0);
                ptrs.push(ple.conv.device_ptr_mut(stream).0);
                ptrs.push(ple.token_hist.device_ptr_mut(stream).0);
                count += 1;
            }
            if count > 0 {
                verify.ple_commit_ptrs = Some(stream.clone_htod(&ptrs)?);
                verify.num_ple_layers = count;
            }
        }
        Ok(())
    }

    fn ensure_commit_graph(&mut self, slot: usize, use_aux: bool) -> anyhow::Result<bool> {
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();
        let keep = slot + 1;

        self.ensure_commit_ptr_tables(use_aux)?;
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let ops = &self.ops;
        let gdn_commit_ptrs = verify.gdn_commit_ptrs.as_ref();
        let qsa_commit_ptrs = verify.qsa_commit_ptrs.as_ref();
        let ple_commit_ptrs = verify.ple_commit_ptrs.as_ref();
        let num_gdn = verify.gdn_rec_k.len();
        let num_qsa = verify.qsa_idx_tail_hist.len();
        let num_ple = verify.num_ple_layers;
        let gdn_state_mode = self.gdn_state_mode;
        let ckey = (slot, use_aux);
        if verify.commit_graphs.contains_key(&ckey) {
            return Ok(false);
        }
        let label = format!("qwen4_commit_slot{slot}_a{}", usize::from(use_aux));
        let graph = capture_graph(stream, &label, || {
            if let Some(ptrs) = gdn_commit_ptrs {
                match gdn_state_mode {
                    Qwen4GdnStateMode::F32 => ops.gdn_commit_replay_batch(
                        stream,
                        ptrs,
                        num_gdn,
                        slot,
                        gdn_conv_stride,
                        keep,
                        None,
                        nk,
                        nv,
                    )?,
                    Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => ops
                        .gdn_commit_replay_batch_u16(
                            stream,
                            ptrs,
                            num_gdn,
                            slot,
                            gdn_conv_stride,
                            keep,
                            None,
                            nk,
                            nv,
                            gdn_state_mode == Qwen4GdnStateMode::Bf16,
                        )?,
                    Qwen4GdnStateMode::Fp8 => ops.gdn_commit_replay_batch_fp8(
                        stream,
                        ptrs,
                        num_gdn,
                        slot,
                        gdn_conv_stride,
                        keep,
                        None,
                        nk,
                        nv,
                    )?,
                }
            }
            ops.qsa_ple_commit_batch(
                stream,
                qsa_commit_ptrs,
                num_qsa,
                qsa_tail_stride,
                ple_commit_ptrs,
                num_ple,
                ple_conv_stride,
                None,
                slot,
                None,
            )?;
            Ok(())
        })?;
        verify.commit_graphs.insert(ckey, graph);
        Ok(true)
    }

    fn ensure_commit_devslot_graph(&mut self, use_aux: bool) -> anyhow::Result<bool> {
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();

        self.ensure_commit_ptr_tables(use_aux)?;
        let verify = self
            .verify
            .as_mut()
            .expect("verify requires verify runtime");
        if verify.commit_devslot_graphs.contains_key(&use_aux) {
            return Ok(false);
        }
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        let ops = &self.ops;
        let gdn_commit_ptrs = verify.gdn_commit_ptrs.as_ref();
        let qsa_commit_ptrs = verify.qsa_commit_ptrs.as_ref();
        let ple_commit_ptrs = verify.ple_commit_ptrs.as_ref();
        let num_gdn = verify.gdn_rec_k.len();
        let num_qsa = verify.qsa_idx_tail_hist.len();
        let num_ple = verify.num_ple_layers;
        let slot_dev = &verify.slot_dev;
        let ple_hist_dev = &verify.ple_hist_dev;
        let gdn_state_mode = self.gdn_state_mode;
        let label = format!("qwen4_commit_devslot_a{}", usize::from(use_aux));
        let graph = capture_graph(stream, &label, || {
            if let Some(ptrs) = gdn_commit_ptrs {
                match gdn_state_mode {
                    Qwen4GdnStateMode::F32 => ops.gdn_commit_replay_batch_slot(
                        stream,
                        ptrs,
                        num_gdn,
                        0,
                        gdn_conv_stride,
                        1,
                        None,
                        nk,
                        nv,
                        Some(slot_dev),
                    )?,
                    Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => ops
                        .gdn_commit_replay_batch_u16_slot(
                            stream,
                            ptrs,
                            num_gdn,
                            0,
                            gdn_conv_stride,
                            1,
                            None,
                            nk,
                            nv,
                            gdn_state_mode == Qwen4GdnStateMode::Bf16,
                            Some(slot_dev),
                        )?,
                    Qwen4GdnStateMode::Fp8 => ops.gdn_commit_replay_batch_fp8_slot(
                        stream,
                        ptrs,
                        num_gdn,
                        0,
                        gdn_conv_stride,
                        1,
                        None,
                        nk,
                        nv,
                        Some(slot_dev),
                    )?,
                }
            }
            ops.qsa_ple_commit_batch(
                stream,
                qsa_commit_ptrs,
                num_qsa,
                qsa_tail_stride,
                ple_commit_ptrs,
                num_ple,
                ple_conv_stride,
                Some(ple_hist_dev),
                0,
                Some(slot_dev),
            )?;
            Ok(())
        })?;
        verify.commit_devslot_graphs.insert(use_aux, graph);
        Ok(true)
    }

    fn commit_verify_slot(
        &mut self,
        slot: usize,
        committed_tokens: &[u32],
        use_aux: bool,
    ) -> anyhow::Result<()> {
        let _ = self.ensure_commit_graph(slot, use_aux)?;
        let verify = self
            .verify
            .as_ref()
            .expect("verify requires verify runtime");
        let has_ple_hist = verify.ple_conv_hist.is_some();
        let ckey = (slot, use_aux);
        verify.commit_graphs.launch(&ckey)?;

        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };
        for &t in committed_tokens {
            self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
        }
        if has_ple_hist {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_htod(&self.ple_hist_host, &mut ple.token_hist)?;
            }
        }
        Ok(())
    }

    /// Commits a winning 1-leaf 2-branch tree path `[0..=branch_parent, leaf_row]` (`keep = branch_parent + 2`):
    /// replays GDN along `[0..=bp, leaf_row]`, copies the single leaf QSA KV slot from
    /// `old_pos + leaf_row` into `old_pos + bp + 1`, restores `idx_tail` + optional leaf group key,
    /// and commits PLE conv/history state.
    #[expect(
        clippy::too_many_lines,
        reason = "replays GDN, QSA KV, BF16/FP8 indexer leaf, and PLE state for 1-leaf verify commit"
    )]
    fn commit_verify_leaf(
        &mut self,
        branch_parent: usize,
        leaf_row: usize,
        old_pos: usize,
        committed_tokens: &[u32],
        use_aux: bool,
    ) -> anyhow::Result<()> {
        // Ensure `gdn_commit_ptrs` is initialized.
        let _ = self.ensure_commit_graph(0, use_aux)?;
        let conv_dim = self.config.linear_conv_dim();
        let gdn_conv_stride = 3 * conv_dim;
        let nk = self.config.linear_num_key_heads;
        let nv = self.config.linear_num_value_heads;
        let qsa_tail_stride = 4 * self.config.indexer_head_dim;
        let idx_dim = self.config.indexer_head_dim;
        let ple_conv_stride = 9 * self.config.hc_hidden_size();
        let keep = branch_parent + 2;
        let leaf_pos = old_pos + branch_parent + 1;
        let src_kv_pos = old_pos + leaf_row;
        let stream = if use_aux {
            &self.aux_stream
        } else {
            &self.stream
        };

        let verify = self
            .verify
            .as_ref()
            .expect("verify requires verify runtime");
        if let Some(ptrs) = verify.gdn_commit_ptrs.as_ref() {
            match self.gdn_state_mode {
                Qwen4GdnStateMode::F32 => self.ops.gdn_commit_replay_batch(
                    stream,
                    ptrs,
                    verify.gdn_rec_k.len(),
                    leaf_row,
                    gdn_conv_stride,
                    keep,
                    Some(leaf_row),
                    nk,
                    nv,
                )?,
                Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => {
                    self.ops.gdn_commit_replay_batch_u16(
                        stream,
                        ptrs,
                        verify.gdn_rec_k.len(),
                        leaf_row,
                        gdn_conv_stride,
                        keep,
                        Some(leaf_row),
                        nk,
                        nv,
                        self.gdn_state_mode == Qwen4GdnStateMode::Bf16,
                    )?;
                }
                Qwen4GdnStateMode::Fp8 => {
                    self.ops.gdn_commit_replay_batch_fp8(
                        stream,
                        ptrs,
                        verify.gdn_rec_k.len(),
                        leaf_row,
                        gdn_conv_stride,
                        keep,
                        Some(leaf_row),
                        nk,
                        nv,
                    )?;
                }
            }
        }
        let mut qsa_idx = 0usize;
        for state in &mut self.layers {
            if let LayerState::Full(q) = state {
                q.kv.copy_slot(stream, src_kv_pos, leaf_pos, &self.config)?;
                let t_src = &verify.qsa_idx_tail_hist[qsa_idx];
                stream.memcpy_dtod(
                    &t_src.slice(leaf_row * qsa_tail_stride..(leaf_row + 1) * qsa_tail_stride),
                    &mut q.idx_tail,
                )?;
                if (leaf_pos & 3) == 3 {
                    let g = leaf_pos >> 2;
                    match &mut q.k_comp_cache {
                        KCompCache::Bf16(buf) => {
                            stream.memcpy_dtod(
                                &verify.qsa_leaf_k_comp[qsa_idx],
                                &mut buf.slice_mut(g * idx_dim..(g + 1) * idx_dim),
                            )?;
                        }
                        KCompCache::Fp8(buf) => {
                            let ptr = buf.device_ptr_mut(stream).0;
                            self.ops.qsa_indexer_write_leaf_fp8(
                                stream,
                                &verify.qsa_leaf_k_comp[qsa_idx],
                                ptr,
                                g,
                            )?;
                        }
                    }
                }
                qsa_idx += 1;
            }
        }
        if let Some(ple_hist) = &verify.ple_conv_hist {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_dtod(
                    &ple_hist.slice(leaf_row * ple_conv_stride..(leaf_row + 1) * ple_conv_stride),
                    &mut ple.conv,
                )?;
            }
        }
        for &t in committed_tokens {
            self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
        }
        if verify.ple_conv_hist.is_some() {
            for ple in self.ple_states.iter_mut().flatten() {
                stream.memcpy_htod(&self.ple_hist_host, &mut ple.token_hist)?;
            }
        }
        Ok(())
    }

    /// Reads the last computed BF16 logits (`[vocab_size]`) to the host as F32.
    ///
    /// # Errors
    ///
    /// Returns an error if the device-to-host copy fails.
    pub fn logits_f32(&self) -> anyhow::Result<Vec<f32>> {
        let raw = self.stream.clone_dtoh(&self.scratch.logits)?;
        Ok(raw.into_iter().map(bf16::to_f32).collect())
    }

    /// Runs exact teacher-forcing evaluation over `tokens[0..T-1]` predicting `tokens[1..T]`,
    /// returning exact full-vocabulary perplexity, Shannon entropy, top-1 accuracy, and
    /// optionally saving/comparing exact F32 full-vocabulary log-probs on GPU.
    ///
    /// Lazily allocates a small chunk-sized logits scratch buffer (`~15-45 MiB`) so normal
    /// serving incurs zero extra VRAM overhead. When `--fp8-dense` is active, evaluates in
    /// 8-token chunks so every dense projection runs on the exact `gemv_fp8_rows` decode path.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens.len() < 2`, exceeds model capacity, I/O fails, or any CUDA
    /// kernel fails.
    #[expect(
        clippy::too_many_lines,
        reason = "chunked teacher-forcing eval with optional streaming save and exact GPU KL compare"
    )]
    pub fn eval_sequence(
        &mut self,
        tokens: &[u32],
        opts: &EvalOptions<'_>,
    ) -> anyhow::Result<SequenceEval> {
        ensure!(
            tokens.len() >= 2,
            "eval_sequence requires at least 2 tokens, got {}",
            tokens.len()
        );
        let num_positions = tokens.len() - 1;
        ensure!(
            num_positions <= self.capacity,
            "eval sequence length {num_positions} exceeds capacity {}",
            self.capacity
        );

        self.reset()?;
        self.ensure_active_mapped(num_positions)?;

        let vocab = self.config.vocab_size;
        let h = self.config.hidden_size;
        let env_eval_chunk = std::env::var("SIPHON_EVAL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let eval_chunk = env_eval_chunk
            .unwrap_or(EVAL_CHUNK)
            .min(self.scratch.max_chunk)
            .min(num_positions);

        let mut logits_dev = self.stream.alloc_zeros::<bf16>(eval_chunk * vocab)?;
        let mut targets_dev = self.stream.alloc_zeros::<u32>(eval_chunk)?;
        let mut target_logp_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;
        let mut entropy_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;
        let mut top1_id_dev = self.stream.alloc_zeros::<u32>(eval_chunk)?;
        let mut top1_logp_dev = self.stream.alloc_zeros::<f32>(eval_chunk)?;

        let need_logp_buf = opts.save_ref_logprobs.is_some() || opts.compare_ref_logprobs.is_some();
        let mut logp_f32_dev = if need_logp_buf {
            Some(self.stream.alloc_zeros::<f32>(eval_chunk * vocab)?)
        } else {
            None
        };
        let mut logp_host = if need_logp_buf {
            vec![0.0f32; eval_chunk * vocab]
        } else {
            Vec::new()
        };

        let mut save_writer = if let Some(path) = opts.save_ref_logprobs {
            let file = File::create(path)
                .with_context(|| format!("creating ref logprobs file {}", path.display()))?;
            let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
            w.write_all(&LOGPROBS_MAGIC)?;
            w.write_all(&(num_positions as u64).to_le_bytes())?;
            w.write_all(&(vocab as u64).to_le_bytes())?;
            Some(w)
        } else {
            None
        };

        let mut ref_reader = if let Some(path) = opts.compare_ref_logprobs {
            let file = File::open(path)
                .with_context(|| format!("opening ref logprobs file {}", path.display()))?;
            let mut r = BufReader::with_capacity(8 * 1024 * 1024, file);
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            ensure!(
                magic == LOGPROBS_MAGIC,
                "{}: invalid logprobs magic {magic:?}",
                path.display()
            );
            let mut u64_buf = [0u8; 8];
            r.read_exact(&mut u64_buf)?;
            let file_positions = u64::from_le_bytes(u64_buf);
            r.read_exact(&mut u64_buf)?;
            let file_vocab = u64::from_le_bytes(u64_buf);
            ensure!(
                file_positions == num_positions as u64,
                "{}: ref has {file_positions} positions, current sequence has {num_positions}",
                path.display()
            );
            ensure!(
                file_vocab == vocab as u64,
                "{}: ref has vocab {file_vocab}, model has vocab {vocab}",
                path.display()
            );
            Some(r)
        } else {
            None
        };

        let mut cmp_bufs = if ref_reader.is_some() {
            Some((
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // ref_target_logp
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // ref_entropy
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // kl_fwd
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // kl_rev
                self.stream.alloc_zeros::<f32>(eval_chunk)?, // jsd
                self.stream.alloc_zeros::<u32>(eval_chunk)?, // top1_agree
                self.stream.alloc_zeros::<u32>(eval_chunk)?, // top5_hit
            ))
        } else {
            None
        };

        let mut sum_nll = 0.0f64;
        let mut sum_entropy = 0.0f64;
        let mut top1_correct = 0usize;

        let mut sum_ref_nll = 0.0f64;
        let mut sum_ref_entropy = 0.0f64;
        let mut sum_kl_fwd = 0.0f64;
        let mut sum_kl_rev = 0.0f64;
        let mut sum_jsd = 0.0f64;
        let mut sum_top1_agree = 0usize;
        let mut sum_top5_hit = 0usize;
        let mut abs_nll_diffs = if ref_reader.is_some() {
            Vec::with_capacity(num_positions)
        } else {
            Vec::new()
        };

        let mut tgt_lp_h = vec![0.0f32; eval_chunk];
        let mut ent_h = vec![0.0f32; eval_chunk];
        let mut top1_h = vec![0u32; eval_chunk];
        let mut ref_tgt_lp_h = vec![0.0f32; eval_chunk];
        let mut ref_ent_h = vec![0.0f32; eval_chunk];
        let mut kl_fwd_h = vec![0.0f32; eval_chunk];
        let mut kl_rev_h = vec![0.0f32; eval_chunk];
        let mut jsd_h = vec![0.0f32; eval_chunk];
        let mut agree_h = vec![0u32; eval_chunk];
        let mut top5_h = vec![0u32; eval_chunk];

        for chunk_start in (0..num_positions).step_by(eval_chunk) {
            let rows = (num_positions - chunk_start).min(eval_chunk);
            let in_slice = &tokens[chunk_start..chunk_start + rows];
            let tgt_slice = &tokens[chunk_start + 1..chunk_start + 1 + rows];

            self.stage_ple_single(in_slice, None)?;
            self.stream
                .memcpy_htod(in_slice, &mut self.scratch.token_ids.slice_mut(..rows))?;
            let pos_i32 = i32::try_from(self.pos)?;
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
            let run_select = (self.pos + rows) > self.config.indexer_budget;
            self.forward_chunk(rows, false, run_select, false)?;

            for &t in in_slice {
                self.ple_hist_host = [self.ple_hist_host[1], i64::from(t)];
            }
            self.pos += rows;

            // Final HC mixer on all `rows` tokens.
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                &self.config,
                &self.weights.final_hc,
                &mut self.scratch,
                rows,
            )?;

            // Project `mixed[..rows * h]` -> `logits_dev[..rows * vocab]`.
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = logits_dev.slice_mut(..rows * vocab);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &hidden_all,
                        &mut logits_all,
                    )],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }

            self.stream
                .memcpy_htod(tgt_slice, &mut targets_dev.slice_mut(..rows))?;

            if save_writer.is_some() || ref_reader.is_none() {
                let out_lp = if save_writer.is_some() {
                    logp_f32_dev.as_mut()
                } else {
                    None
                };
                self.ops.log_softmax_eval(
                    &self.stream,
                    &logits_dev.slice(..rows * vocab),
                    &targets_dev.slice(..rows),
                    out_lp,
                    &mut target_logp_dev.slice_mut(..rows),
                    &mut entropy_dev.slice_mut(..rows),
                    &mut top1_id_dev.slice_mut(..rows),
                    &mut top1_logp_dev.slice_mut(..rows),
                    rows,
                    vocab,
                )?;
                if let Some(writer) = &mut save_writer {
                    let lp_dev = logp_f32_dev.as_ref().expect("allocated for save");
                    self.stream.memcpy_dtoh(
                        &lp_dev.slice(..rows * vocab),
                        &mut logp_host[..rows * vocab],
                    )?;
                    self.stream.synchronize()?;
                    write_f32_le_slice(writer, &logp_host[..rows * vocab])?;
                }
                if ref_reader.is_none() {
                    self.stream
                        .memcpy_dtoh(&target_logp_dev.slice(..rows), &mut tgt_lp_h[..rows])?;
                    self.stream
                        .memcpy_dtoh(&entropy_dev.slice(..rows), &mut ent_h[..rows])?;
                    self.stream
                        .memcpy_dtoh(&top1_id_dev.slice(..rows), &mut top1_h[..rows])?;
                    self.stream.synchronize()?;
                    for i in 0..rows {
                        sum_nll -= f64::from(tgt_lp_h[i]);
                        sum_entropy += f64::from(ent_h[i]);
                        if top1_h[i] == tgt_slice[i] {
                            top1_correct += 1;
                        }
                    }
                }
            }

            if let (
                Some(reader),
                Some(lp_dev),
                Some((ref_tgt_d, ref_ent_d, kl_fwd_d, kl_rev_d, jsd_d, agree_d, top5_d)),
            ) = (&mut ref_reader, &mut logp_f32_dev, &mut cmp_bufs)
            {
                read_f32_le_slice(reader, &mut logp_host[..rows * vocab])?;
                self.stream.memcpy_htod(
                    &logp_host[..rows * vocab],
                    &mut lp_dev.slice_mut(..rows * vocab),
                )?;
                self.ops.compare_logprobs_f32(
                    &self.stream,
                    &lp_dev.slice(..rows * vocab),
                    &logits_dev.slice(..rows * vocab),
                    &targets_dev.slice(..rows),
                    &mut ref_tgt_d.slice_mut(..rows),
                    &mut target_logp_dev.slice_mut(..rows),
                    &mut ref_ent_d.slice_mut(..rows),
                    &mut entropy_dev.slice_mut(..rows),
                    &mut kl_fwd_d.slice_mut(..rows),
                    &mut kl_rev_d.slice_mut(..rows),
                    &mut jsd_d.slice_mut(..rows),
                    &mut agree_d.slice_mut(..rows),
                    &mut top5_d.slice_mut(..rows),
                    &mut top1_id_dev.slice_mut(..rows),
                    rows,
                    vocab,
                )?;
                self.stream
                    .memcpy_dtoh(&ref_tgt_d.slice(..rows), &mut ref_tgt_lp_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&target_logp_dev.slice(..rows), &mut tgt_lp_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&ref_ent_d.slice(..rows), &mut ref_ent_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&entropy_dev.slice(..rows), &mut ent_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&kl_fwd_d.slice(..rows), &mut kl_fwd_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&kl_rev_d.slice(..rows), &mut kl_rev_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&jsd_d.slice(..rows), &mut jsd_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&agree_d.slice(..rows), &mut agree_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&top5_d.slice(..rows), &mut top5_h[..rows])?;
                self.stream
                    .memcpy_dtoh(&top1_id_dev.slice(..rows), &mut top1_h[..rows])?;
                self.stream.synchronize()?;

                for i in 0..rows {
                    let test_logp = f64::from(tgt_lp_h[i]);
                    let ref_logp = f64::from(ref_tgt_lp_h[i]);
                    sum_nll -= test_logp;
                    sum_entropy += f64::from(ent_h[i]);
                    if top1_h[i] == tgt_slice[i] {
                        top1_correct += 1;
                    }
                    sum_ref_nll -= ref_logp;
                    sum_ref_entropy += f64::from(ref_ent_h[i]);
                    sum_kl_fwd += f64::from(kl_fwd_h[i]);
                    sum_kl_rev += f64::from(kl_rev_h[i]);
                    sum_jsd += f64::from(jsd_h[i]);
                    sum_top1_agree += agree_h[i] as usize;
                    sum_top5_hit += top5_h[i] as usize;
                    abs_nll_diffs.push((ref_logp - test_logp).abs());
                }
            }
        }

        if let Some(mut writer) = save_writer {
            writer.flush()?;
        }

        let n = num_positions as f64;
        let mean_nll = sum_nll / n;
        let ppl = mean_nll.exp();
        let mean_entropy = sum_entropy / n;
        let top1_acc = (top1_correct as f64) / n;

        let comparison = if ref_reader.is_some() {
            let ref_mean_nll = sum_ref_nll / n;
            let ref_ppl = ref_mean_nll.exp();
            abs_nll_diffs.sort_by(f64::total_cmp);
            let mean_abs_nll_diff = abs_nll_diffs.iter().sum::<f64>() / n;
            let p95_idx = ((abs_nll_diffs.len() * 95) / 100).min(abs_nll_diffs.len() - 1);
            let p95_abs_nll_diff = abs_nll_diffs[p95_idx];
            let max_abs_nll_diff = abs_nll_diffs.last().copied().unwrap_or(0.0);
            Some(LogprobComparison {
                ref_mean_nll,
                ref_ppl,
                delta_ppl: ppl - ref_ppl,
                delta_nll: mean_nll - ref_mean_nll,
                ref_mean_entropy: sum_ref_entropy / n,
                kl_fwd: sum_kl_fwd / n,
                kl_rev: sum_kl_rev / n,
                jsd: sum_jsd / n,
                top1_agree: (sum_top1_agree as f64) / n,
                top5_hit: (sum_top5_hit as f64) / n,
                mean_abs_nll_diff,
                p95_abs_nll_diff,
                max_abs_nll_diff,
            })
        } else {
            None
        };

        Ok(SequenceEval {
            num_positions,
            mean_nll,
            ppl,
            mean_entropy,
            top1_acc,
            comparison,
        })
    }

    fn mtp_sync_one_from_last_hyper(&mut self, token: u32) -> anyhow::Result<()> {
        let hc_h = self.config.hc_hidden_size();
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_dtod(&mtp.last_target_hyper, &mut mtp.hyper_in.slice_mut(..hc_h))?;
        }
        self.mtp_sync_from_hyper_in(&[token])
    }

    fn mtp_sync_from_hyper_in(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let mut tok_view = self.scratch.token_ids.slice_mut(..rows);
        self.stream.memcpy_htod(tokens, &mut tok_view)?;
        let cur_pos = self.mtp.as_ref().expect("mtp present").pos;
        let pos_i32 = i32::try_from(cur_pos)?;
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
        }
        let run_select = (cur_pos + rows) > self.config.indexer_budget;
        if rows <= MAX_QWEN4_VERIFY {
            let skey = (rows, run_select);
            let need_capture = !self
                .mtp
                .as_ref()
                .expect("mtp present")
                .sync_graphs
                .contains_key(&skey);
            if need_capture {
                let label = format!("qwen4_mtp_sync_r{rows}_s{}", usize::from(run_select));
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward(
                        rows,
                        false,
                        run_select,
                        false,
                        MtpHeadMode::FullLogits,
                        None,
                        false,
                        false,
                        false,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                self.mtp
                    .as_mut()
                    .expect("mtp present")
                    .sync_graphs
                    .insert(skey, graph);
            }
            self.mtp
                .as_ref()
                .expect("mtp present")
                .sync_graphs
                .launch(&skey)?;
        } else {
            self.mtp_forward(
                rows,
                false,
                run_select,
                false,
                MtpHeadMode::FullLogits,
                None,
                false,
                false,
                false,
            )?;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.pos += rows;
        }
        Ok(())
    }

    fn mtp_sync_from_hyper_in_mm(
        &mut self,
        tokens: &[u32],
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
    ) -> anyhow::Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let mut tok_view = self.scratch.token_ids.slice_mut(..rows);
        self.stream.memcpy_htod(tokens, &mut tok_view)?;
        let cur_pos = self.mtp.as_ref().expect("mtp present").pos;
        let pos_i32 = i32::try_from(cur_pos)?;
        if let Some(mtp) = &mut self.mtp {
            self.stream
                .memcpy_htod(&[pos_i32, self.rope_delta], &mut mtp.pos_dev)?;
        }
        let run_select = (cur_pos + rows) > self.config.indexer_budget;
        self.mtp_forward_mm(
            rows,
            false,
            run_select,
            false,
            MtpHeadMode::FullLogits,
            None,
            false,
            false,
            false,
            visuals,
            mrope,
        )?;
        if let Some(mtp) = &mut self.mtp {
            mtp.pos += rows;
        }
        Ok(())
    }

    /// Runs the bundled 1-layer MTP drafter on `mtp.hyper_in[..rows]` and `scratch.token_ids[..rows]`.
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "keeps MTP 1-layer forward and CUDA-graph capture flags explicit"
    )]
    fn mtp_forward(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        save_hyper_out: bool,
        head_mode: MtpHeadMode,
        shortlist: Option<(usize, usize)>,
        allow_aux_fork: bool,
        prefer_flashhead: bool,
        from_verify_hyper: bool,
    ) -> anyhow::Result<()> {
        self.mtp_forward_mm(
            rows,
            compute_logits,
            run_select,
            save_hyper_out,
            head_mode,
            shortlist,
            allow_aux_fork,
            prefer_flashhead,
            from_verify_hyper,
            &[],
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "keeps MTP 1-layer forward, visual scatter, 3D M-RoPE, and CUDA-graph capture flags explicit"
    )]
    fn mtp_forward_mm(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        save_hyper_out: bool,
        head_mode: MtpHeadMode,
        shortlist: Option<(usize, usize)>,
        allow_aux_fork: bool,
        prefer_flashhead: bool,
        from_verify_hyper: bool,
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;

        let mtp_w: &Qwen4MtpWeights = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp = self.mtp.as_mut().context("MTP runtime not initialized")?;

        if from_verify_hyper {
            if self.dflash2.is_none() {
                self.stream
                    .memcpy_dtod(&mtp.idx_tail_post0, &mut mtp.state.idx_tail)?;
            }
            let slot = rows - 1;
            self.stream.memcpy_dtod(
                &mtp.verify_hyper.slice(slot * hc_h..(slot + 1) * hc_h),
                &mut mtp.last_target_hyper,
            )?;
        }

        // 1. Dual-stream input fusion (`residual_linear_shared`):
        //    `e = fc_embedding(rms_norm_1p(embed[tok], pre_fc_norm_embedding))`
        //    `h[s] = fc_hidden(rms_norm_1p(hyper_in[s], pre_fc_norm_hidden[s]))`
        //    `hyper = h[s] + e`
        self.ops.embed_only(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut mtp.embed_in.slice_mut(..rows * h),
            rows,
            h,
        )?;
        for &(dst_row, ref emb, count) in visuals {
            self.ops.scatter_hyper(
                &self.stream,
                emb,
                &mut mtp.embed_in.slice_mut(..rows * h),
                dst_row,
                count,
                h,
                1,
            )?;
        }
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.embed_in.slice(..rows * h),
            &mtp_w.pre_fc_norm_embedding,
            &mut mtp.embed_norm.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;
        let hyper_src = if from_verify_hyper {
            mtp.verify_hyper.slice(..rows * hc_h)
        } else {
            mtp.hyper_in.slice(..rows * hc_h)
        };
        self.ops.rms_norm_1p(
            &self.stream,
            &hyper_src,
            &mtp_w.pre_fc_norm_hidden,
            &mut mtp.hyper_norm.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            eps,
        )?;

        {
            let e_in = mtp.embed_norm.slice(..rows * h);
            let mut e_out = mtp.embed_proj.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_embedding, &e_in, &mut e_out)],
                rows,
                &mut self.fp8_scratch,
            )?;
            let h_in = mtp.hyper_norm.slice(..rows * hc_h);
            let mut h_out = mtp.hyper_proj.slice_mut(..rows * hc_h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_hidden, &h_in, &mut h_out)],
                rows * cfg.hc_count,
                &mut self.fp8_scratch,
            )?;
        }
        self.ops.mtp_fuse_add(
            &self.stream,
            &mtp.hyper_proj.slice(..rows * hc_h),
            &mtp.embed_proj.slice(..rows * h),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 2. Attention HC pre-mix + QSA layer 0 + HC inject.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.attn_hc,
            &mut self.scratch,
            rows,
        )?;

        let qsa = &mtp_w.attn;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [
                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                ],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        let fused_prep_idx = !run_select && (1..=8).contains(&rows) && mrope.is_none();
        if fused_prep_idx && let QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s } = &mut mtp.state.kv {
            let k_comp_ptr = mtp.state.k_comp_cache.device_ptr_mut_u64(&self.stream);
            let idx_fp8 = mtp.state.k_comp_cache.is_fp8();
            self.ops.qsa_prep_kv_idx_k_fp8_raw(
                &self.stream,
                &self.scratch.qkv.slice(..rows * q_dim * 2),
                &self.scratch.k_proj.slice(..rows * kv_dim),
                &self.scratch.v_proj.slice(..rows * kv_dim),
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.q_norm,
                &qsa.k_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                k_q,
                k_s,
                v_q,
                v_s,
                &mut mtp.state.idx_tail,
                k_comp_ptr,
                idx_fp8,
                &mtp.pos_dev,
                rows,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                eps,
                rope_theta,
            )?;
        } else {
            mtp.state.kv.prep_kv_mrope(
                &self.ops,
                &self.stream,
                &self.scratch.qkv.slice(..rows * q_dim * 2),
                &self.scratch.k_proj.slice(..rows * kv_dim),
                &self.scratch.v_proj.slice(..rows * kv_dim),
                &qsa.q_norm,
                &qsa.k_norm,
                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                &mtp.pos_dev,
                None,
                mrope,
                rows,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                eps,
                rope_theta,
            )?;
            let k_comp_ptr = mtp.state.k_comp_cache.device_ptr_mut_u64(&self.stream);
            let idx_fp8 = mtp.state.k_comp_cache.is_fp8();
            self.ops.qsa_indexer_mrope_raw(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_q_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.q_idx,
                &mut mtp.state.idx_tail,
                k_comp_ptr,
                idx_fp8,
                &mut self.scratch.selected_groups,
                &mut self.scratch.idx_scores,
                &mtp.pos_dev,
                mrope,
                rows,
                group_budget,
                self.scratch.max_groups,
                eps,
                rope_theta,
                run_select,
            )?;
        }
        mtp.state.kv.attention(
            &self.ops,
            &self.stream,
            &self.scratch.z_or_q.slice(..rows * q_dim),
            &self.scratch.core_or_gate.slice(..rows * q_dim),
            &self.scratch.selected_groups,
            self.scratch.qsa_host_stage.as_mut(),
            self.scratch.qsa_split.as_mut(),
            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
            &mtp.pos_dev,
            None,
            None,
            rows,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            group_budget,
            !run_select,
        )?;

        {
            let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
            let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        // Fused Attention HC inject + MLP HC RMSNorm (PDL), then MLP HC pre-mix.
        self.ops.hc_inject_rms_norm_1p(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            &mtp_w.mlp_hc.hc_norm,
            &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
            eps,
        )?;

        // 3. MLP HC pre-mix + routed MoE + HC inject.
        Self::run_hc_inner(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.mlp_hc,
            &mut self.scratch,
            rows,
            true,
        )?;

        let moe = &mtp_w.moe;
        let use_nvfp4_dedup = matches!(moe.routed, Qwen4MtpRoutedExperts::Nvfp4 { .. })
            && (2..=64).contains(&rows)
            && cfg.num_experts == 256
            && cfg.num_experts_per_tok == 8
            && cfg.moe_intermediate_size == 512
            && h == 2048;
        let mut fused_shared_swiglu = false;
        let mut shared_forked = false;
        let mut did_router = false;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut router_out = self
                .scratch
                .router_logits
                .slice_mut(..rows * cfg.num_experts);
            let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
            let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
            let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
            if let (Some(sg_bf), Some(su_bf)) =
                (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
            {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Bf16Proj::new(&moe.gate, &x, &mut router_out),
                        Bf16Proj::new(sg_bf, &x, &mut gate_out),
                        Bf16Proj::new(su_bf, &x, &mut up_out),
                        Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                    ],
                    rows,
                )?;
            } else if allow_aux_fork
                && rows == 1
                && h == 2048
                && s_inter == 512
                && let (
                    Qwen4DenseMatrix::Fp8(sg_f),
                    Qwen4DenseMatrix::Fp8(su_f),
                    Qwen4DenseMatrix::Fp8(sd_f),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                )
            {
                self.fork_event.record(&self.stream)?;
                self.aux_stream.wait(&self.fork_event)?;
                {
                    let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                    self.ops.shared_gate_up_swiglu_fp8_rows(
                        &self.aux_stream,
                        &sg_f.q,
                        &sg_f.scale,
                        &su_f.q,
                        &su_f.scale,
                        &x,
                        &mut sh_act,
                        rows,
                        s_inter,
                    )?;
                }
                {
                    let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                    let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                    let seg = [(
                        sd_f.q.device_ptr(&self.aux_stream).0,
                        sd_f.scale.device_ptr(&self.aux_stream).0,
                        out_sd.device_ptr_mut(&self.aux_stream).0,
                        h,
                    )];
                    self.ops.linear_fp8_warp_rows(
                        &self.aux_stream,
                        &seg,
                        x_sd.device_ptr(&self.aux_stream).0,
                        rows,
                        s_inter,
                    )?;
                }
                self.join_event.record(&self.aux_stream)?;
                shared_forked = true;
                fused_shared_swiglu = true;
                if cfg.num_experts == 256 && cfg.num_experts_per_tok <= 16 {
                    self.ops.moe_router_gemv_top8_bf16(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.router_done,
                        rows,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                    did_router = true;
                } else {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                }
            } else {
                if rows == 1
                    && !use_nvfp4_dedup
                    && h == 2048
                    && cfg.num_experts == 256
                    && cfg.num_experts_per_tok <= 16
                {
                    self.ops.moe_router_gemv_top8_bf16(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.router_done,
                        rows,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                    did_router = true;
                } else if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                }
                if let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                    (&moe.shared_gate_proj, &moe.shared_up_proj)
                    && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                {
                    self.ops.shared_gate_up_swiglu_fp8_rows(
                        &self.stream,
                        &sg_f.q,
                        &sg_f.scale,
                        &su_f.q,
                        &su_f.scale,
                        &x,
                        &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                        rows,
                        s_inter,
                    )?;
                    fused_shared_swiglu = true;
                } else {
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
            }
        }

        if !did_router {
            if use_nvfp4_dedup {
                self.ops.moe_router_dedup_256(
                    &self.stream,
                    &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                    &mut self.scratch.topk_ids,
                    &mut self.scratch.topk_weights,
                    &mut self.scratch.moe_dedup_meta,
                    &mut self.scratch.moe_dedup_count,
                    rows,
                    cfg.norm_topk_prob,
                )?;
            } else {
                self.ops.moe_router(
                    &self.stream,
                    &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                    &mut self.scratch.topk_ids,
                    &mut self.scratch.topk_weights,
                    rows,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                    cfg.norm_topk_prob,
                )?;
            }
        }
        if !fused_shared_swiglu {
            self.ops.swiglu(
                &self.stream,
                &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                &self.scratch.shared_up_proj.slice(..rows * s_inter),
                &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                rows * s_inter,
            )?;
        }
        if !shared_forked {
            let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
            let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }
        let shared_ready = shared_forked.then_some(&self.join_event);
        if use_nvfp4_dedup
            && let Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
            } = &moe.routed
        {
            self.ops.experts_nvfp4_dedup_with_wait(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.moe_dedup_meta,
                &self.scratch.moe_dedup_count,
                &self.scratch.topk_weights,
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
                &mut self.scratch.expert_mid,
                &mut self.scratch.moe_down_part,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.moe_intermediate_size,
                h,
                shared_ready,
                false,
            )?;
        } else {
            run_mtp_routed_experts(
                &self.ops,
                &self.stream,
                &moe.routed,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.topk_ids,
                &self.scratch.topk_weights,
                &mut self.scratch.expert_mid,
                &mut self.scratch.expert_group,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                cfg.moe_intermediate_size,
                h,
                shared_ready,
            )?;
        }
        self.ops.hc_inject(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            rows,
            h,
            cfg.hc_count,
        )?;

        if save_hyper_out && !(rows > 1 && compute_logits) {
            self.stream
                .memcpy_dtod(&self.scratch.hyper.slice(..hc_h), &mut mtp.hyper_out)?;
        }

        // 4. Final MTP HC mixer + shared `lm_head` + greedy argmax on the last row only.
        if compute_logits {
            if rows > 1 {
                let last_hc_start = (rows - 1) * hc_h;
                self.stream.memcpy_dtod(
                    &self
                        .scratch
                        .hyper
                        .slice(last_hc_start..last_hc_start + hc_h),
                    &mut mtp.hyper_out,
                )?;
                self.stream
                    .memcpy_dtod(&mtp.hyper_out, &mut self.scratch.hyper.slice_mut(..hc_h))?;
            }
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &mtp_w.final_hc,
                &mut self.scratch,
                1,
            )?;
            let last_hidden = self.scratch.mixed.slice(..h);
            if self.dflash2.is_some() {
                self.stream.memcpy_dtod(&last_hidden, &mut mtp.last_h_mtp)?;
            }
            // Use FlashHead semantic clusters (16K tokens by default) across both greedy and
            // fused-sampled MTP drafting (4x–6x less NVFP4 LM-head bandwidth and compact-sampler
            // work than the 96K static shortlist; 100% lossless via exact target verification).
            // Set `SIPHON_MTP_FLASHHEAD_ALWAYS=0` to revert to the static 96K shortlist.
            let fh_enabled =
                std::env::var("SIPHON_MTP_FLASHHEAD_ALWAYS").ok().as_deref() != Some("0");
            let fh_step1 = std::env::var("SIPHON_MTP_FLASHHEAD_STEP1").ok().as_deref() == Some("1");
            let use_fh = self.dflash2.is_none()
                && mtp.flashhead.is_some()
                && (shortlist.is_none()
                    || ((fh_enabled || (prefer_flashhead && fh_step1))
                        && matches!(head_mode, MtpHeadMode::Greedy | MtpHeadMode::FusedSampled)));
            let did_fused = match head_mode {
                MtpHeadMode::Greedy => {
                    if use_fh && let Some(fh) = &mut mtp.flashhead {
                        let (w, s, s2, vocab_n) = if let Some(nv) = &mtp.nvfp4_lm_head {
                            (&nv.w, &nv.s, &nv.s2, nv.vocab)
                        } else if let Qwen4DenseMatrix::Nvfp4(nv) = &self.weights.lm_head
                            && nv.k == 2048
                        {
                            (&nv.w, &nv.s, &nv.s2, nv.rows)
                        } else {
                            unreachable!("FlashHead only built when NVFP4 lm_head is present")
                        };
                        self.ops.lm_head_nvfp4_flashhead_argmax_1row_conf(
                            &self.stream,
                            &fh.centroids_q,
                            &fh.centroids_s,
                            &fh.cluster_tile_start,
                            &fh.cluster_tile_count,
                            &fh.vocab_id_perm,
                            &mut fh.centroid_scores,
                            &mut fh.active_tiles,
                            w,
                            s,
                            s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            fh.num_clusters,
                            fh.budget_tiles,
                            vocab_n,
                        )?;
                        true
                    } else if let Some(nv_head) = &mtp.nvfp4_lm_head {
                        self.ops.lm_head_nvfp4_argmax_1row_conf(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            nv_head.vocab,
                            shortlist,
                        )?;
                        true
                    } else if let Qwen4DenseMatrix::Nvfp4(nv_head) = &self.weights.lm_head
                        && nv_head.k == 2048
                    {
                        self.ops.lm_head_nvfp4_argmax_1row_conf(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut mtp.argmax_vals2,
                            &mut mtp.argmax_idxs2,
                            &mut mtp.argmax_sum_exp,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            &mut mtp.pending_t1_meta,
                            nv_head.rows,
                            shortlist,
                        )?;
                        true
                    } else {
                        self.linear.lm_head_argmax(
                            &self.stream,
                            &self.ops,
                            &self.weights.lm_head,
                            &last_hidden,
                            &mut self.scratch.argmax_vals,
                            &mut self.scratch.argmax_idxs,
                            &mut self.scratch.next_token,
                            1,
                        )?
                    }
                }
                MtpHeadMode::FusedSampled => {
                    if use_fh && let Some(fh) = &mut mtp.flashhead {
                        let (w, s, s2, vocab_n) = if let Some(nv) = &mtp.nvfp4_lm_head {
                            (&nv.w, &nv.s, &nv.s2, nv.vocab)
                        } else if let Qwen4DenseMatrix::Nvfp4(nv) = &self.weights.lm_head
                            && nv.k == 2048
                        {
                            (&nv.w, &nv.s, &nv.s2, nv.rows)
                        } else {
                            unreachable!("FlashHead only built when NVFP4 lm_head is present")
                        };
                        self.ops.lm_head_nvfp4_flashhead_sample_1row(
                            &self.stream,
                            &fh.centroids_q,
                            &fh.centroids_s,
                            &fh.cluster_tile_start,
                            &fh.cluster_tile_count,
                            &fh.vocab_id_perm,
                            &mut fh.centroid_scores,
                            &mut fh.active_tiles,
                            &mut fh.cand_ids_scratch,
                            w,
                            s,
                            s2,
                            &last_hidden,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            fh.num_clusters,
                            fh.budget_tiles,
                            vocab_n,
                        )?;
                        true
                    } else if let Some(nv_head) = &mtp.nvfp4_lm_head {
                        self.ops.lm_head_nvfp4_sample_1row(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            None,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            nv_head.vocab,
                            shortlist,
                        )?;
                        true
                    } else if let Qwen4DenseMatrix::Nvfp4(nv_head) = &self.weights.lm_head
                        && nv_head.k == 2048
                    {
                        self.ops.lm_head_nvfp4_sample_1row(
                            &self.stream,
                            &nv_head.w,
                            &nv_head.s,
                            &nv_head.s2,
                            &last_hidden,
                            None,
                            &mut self.scratch.logits,
                            &mut self.scratch.argmax_vals,
                            &mtp.draft_race_dev,
                            &mtp.sample_pos_dev,
                            &mut self.scratch.next_token,
                            &mut mtp.pending_t1_conf,
                            nv_head.rows,
                            shortlist,
                        )?;
                        true
                    } else {
                        false
                    }
                }
                MtpHeadMode::FullLogits => false,
            };
            if !did_fused {
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &last_hidden,
                        &mut self.scratch.logits,
                    )],
                    1,
                    &mut self.fp8_scratch,
                )?;
                if head_mode == MtpHeadMode::Greedy {
                    self.ops.argmax_bf16(
                        &self.stream,
                        &self.scratch.logits,
                        &mut self.scratch.next_token,
                        cfg.vocab_size,
                    )?;
                }
            }
            if head_mode != MtpHeadMode::FullLogits {
                self.stream
                    .memcpy_dtod(&self.scratch.next_token, &mut mtp.pending_t1_tok)?;
                if from_verify_hyper && self.dflash2.is_none() {
                    self.stream.memcpy_dtod(
                        &self.scratch.next_token,
                        &mut mtp.draft_tokens_dev.slice_mut(..1),
                    )?;
                    self.stream
                        .memcpy_dtod(&mtp.state.idx_tail, &mut mtp.idx_tail_post0)?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards hyper-connection pre-mix arguments with default un-prequantized state"
    )]
    fn run_hc_inner(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
        skip_norm: bool,
    ) -> anyhow::Result<()> {
        Self::run_hc_inner_with_state(
            linear,
            ops,
            fp8_scratch,
            stream,
            cfg,
            hc,
            scratch,
            rows,
            skip_norm,
            false,
            false,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "handles BF16, FP8 small-batch, and pre-quantized prefill hyper-connection paths inline"
    )]
    fn run_hc_inner_with_state(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
        skip_norm: bool,
        prequant_ready: bool,
        inj_ready: bool,
        inv_rms_ready: bool,
    ) -> anyhow::Result<()> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let lr = cfg.hc_lowrank;

        if !skip_norm {
            ops.rms_norm_1p(
                stream,
                &scratch.hyper.slice(..rows * hc_h),
                &hc.hc_norm,
                &mut scratch.hyper_normed.slice_mut(..rows * hc_h),
                rows * cfg.hc_count,
                h,
                cfg.rms_norm_eps,
            )?;
        }

        // Fast fused path for BF16 HC decode (`rows == 1`, `hc_count = 4`, `hc_lowrank = 256`):
        // collapses `hc_silu_div + input_mix_up + hc_mix` into 1 PDL kernel. For `rows >= 2`,
        // `LinearRows` Tensor Core MMA (`rows_bf16_k256`) + vectorized `hc_mix` is faster.
        if let (Some(down_bf), Some(up_bf)) =
            (hc.input_mix_down.as_bf16(), hc.input_mix_up.as_bf16())
            && rows == 1
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            if let Some(inject) = &hc.block_inject {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                linear.gemm_bf16(
                    stream,
                    &mut [
                        Bf16Proj::new(down_bf, &hn, &mut down_v),
                        Bf16Proj::new(inject, &hn, &mut inj_v),
                    ],
                    rows,
                )?;
                ops.hc_up_mix_bf16(
                    stream,
                    up_bf,
                    &scratch.hc_down.slice(..rows * lr),
                    Some(&scratch.hc_inj_logits),
                    &scratch.hyper_normed.slice(..rows * hc_h),
                    Some(&mut scratch.hc_inj_w),
                    &mut scratch.mixed.slice_mut(..rows * h),
                    rows,
                    h,
                    true,
                )?;
            } else {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                linear.gemm_bf16(
                    stream,
                    &mut [Bf16Proj::new(down_bf, &hn, &mut down_v)],
                    rows,
                )?;
                ops.hc_up_mix_bf16(
                    stream,
                    up_bf,
                    &scratch.hc_down.slice(..rows * lr),
                    None,
                    &scratch.hyper_normed.slice(..rows * hc_h),
                    None,
                    &mut scratch.mixed.slice_mut(..rows * h),
                    rows,
                    h,
                    true,
                )?;
            }
            return Ok(());
        }

        // Fast fused 2-kernel PDL Tensor Core path for FP8 HC decode/verify (`rows = 1..=8`,
        // `hidden = 2048`, `hc_count = 4`, `lr = 256`): collapses `hc_down + block_inject +
        // hc_silu_div + input_mix_up + hc_mix` into 2 PDL kernels with 0 `hc_down`/`hc_up` DRAM
        // round-trips and 100% bit-exact row invariance (`rows = 1` == `rows = 2..=8`).
        if let (Qwen4DenseMatrix::Fp8(down_fp8), Qwen4DenseMatrix::Fp8(up_fp8)) =
            (&hc.input_mix_down, &hc.input_mix_up)
            && (1..=64).contains(&rows)
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_w, inj_out) = if let Some(inject) = &hc.block_inject {
                (Some(inject), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_fp8_fused_rows(
                stream,
                &down_fp8.q,
                &down_fp8.scale,
                &up_fp8.q,
                &up_fp8.scale,
                inj_w,
                &hn,
                &mut scratch.hc_down_partials,
                &mut scratch.hc_down,
                &mut mixed,
                inj_out,
                rows,
            );
        }

        if let (Qwen4DenseMatrix::Nvfp4(down_nv), Qwen4DenseMatrix::Nvfp4(up_nv)) =
            (&hc.input_mix_down, &hc.input_mix_up)
            && (1..=64).contains(&rows)
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
        {
            let hn = scratch.hyper_normed.slice(..rows * hc_h);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_w, inj_out) = if let Some(inject) = &hc.block_inject {
                (Some(inject), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_nvfp4_fused_rows(
                stream,
                &down_nv.w,
                &down_nv.s,
                &down_nv.s2,
                &up_nv.w,
                &up_nv.s,
                &up_nv.s2,
                inj_w,
                &hn,
                &mut scratch.hc_down_partials,
                &mut scratch.hc_down,
                &mut mixed,
                inj_out,
                rows,
            );
        }

        let hn = scratch.hyper_normed.slice(..rows * hc_h);
        let mut did_silu_div = false;
        match &hc.input_mix_down {
            Qwen4DenseMatrix::Fp8(down_fp8)
                if (1..=8).contains(&rows) && hc_h.is_multiple_of(16) =>
            {
                let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                if let Some(inject) = &hc.block_inject {
                    ops.hc_down_fp8_rows(
                        stream,
                        &down_fp8.q,
                        &down_fp8.scale,
                        Some(inject),
                        &hn,
                        &mut down_v,
                        Some(&mut scratch.hc_inj_w),
                        rows,
                        lr,
                        cfg.hc_count,
                        hc_h,
                    )?;
                } else {
                    ops.hc_down_fp8_rows(
                        stream,
                        &down_fp8.q,
                        &down_fp8.scale,
                        None,
                        &hn,
                        &mut down_v,
                        None,
                        rows,
                        lr,
                        cfg.hc_count,
                        hc_h,
                    )?;
                }
                did_silu_div = true;
            }
            Qwen4DenseMatrix::Bf16 { w: down_bf, .. } => {
                if let Some(inject) = &hc.block_inject {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                    linear.gemm_bf16(
                        stream,
                        &mut [
                            Bf16Proj::new(down_bf, &hn, &mut down_v),
                            Bf16Proj::new(inject, &hn, &mut inj_v),
                        ],
                        rows,
                    )?;
                } else {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    linear.gemm_bf16(
                        stream,
                        &mut [Bf16Proj::new(down_bf, &hn, &mut down_v)],
                        rows,
                    )?;
                }
            }
            Qwen4DenseMatrix::Fp8(_) | Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => {
                {
                    let mut down_v = scratch.hc_down.slice_mut(..rows * lr);
                    if prequant_ready
                        && rows > 32
                        && hc.input_mix_down.is_fp8()
                        && linear.supports_mxfp8_prequant()
                    {
                        linear.run_quantized(
                            stream,
                            &hc.input_mix_down,
                            &mut down_v,
                            rows,
                            fp8_scratch,
                        )?;
                    } else {
                        linear.run(
                            stream,
                            ops,
                            &mut [DenseProj::new(&hc.input_mix_down, &hn, &mut down_v)],
                            rows,
                            fp8_scratch,
                        )?;
                    }
                }
                if !inj_ready && let Some(inject) = &hc.block_inject {
                    let mut inj_v = scratch.hc_inj_logits.slice_mut(..rows * cfg.hc_count);
                    if rows <= 8 {
                        ops.tiny_gemv_bf16_rows(
                            stream,
                            inject,
                            &hn,
                            &mut inj_v,
                            rows,
                            cfg.hc_count,
                            hc_h,
                        )?;
                    } else {
                        linear.gemm_bf16(
                            stream,
                            &mut [Bf16Proj::new(inject, &hn, &mut inj_v)],
                            rows,
                        )?;
                    }
                }
            }
        }

        // Fast fused sm_89 prefill path: combines `hc_silu_div + FP8 quant + input_mix_up +
        // hc_mix`, eliminating `up_logits [rows, 8192]` DRAM write/read traffic (5.56 GB at L=2048).
        // On sm_120a, TMA `gemm_fp8_tma_128x192` + L2-hot `hc_mix` (96 MB L2) is already ~2x faster.
        if cfg!(sm89)
            && !did_silu_div
            && rows > 32
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
            && let Qwen4DenseMatrix::Fp8(up_fp8) = &hc.input_mix_up
        {
            let mut slots = fp8_scratch.split_slots_mut(rows, lr, 1)?;
            let (mut x_q, mut x_s) = slots.remove(0);
            let down_in = scratch.hc_down.slice(..rows * lr);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_logits, inj_w) = if hc.block_inject.is_some() {
                (Some(&scratch.hc_inj_logits), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_up_mix_prefill_fp8_sm89(
                stream,
                &down_in,
                inj_logits,
                &mut x_q,
                &mut x_s,
                inj_w,
                &up_fp8.q,
                &up_fp8.scale,
                &hn,
                &mut mixed,
                rows,
            );
        }

        // Fast fused Blackwell (`sm_120a`) prefill MXFP8 HC path: combines `hc_silu_div + MXFP8
        // quant + input_mix_up (mxf8f6f4) + hc_mix_from_hyper / hc_mix`, eliminating 100% of
        // `hc_up [rows, 8192]` global write/read traffic and the separate `hc_mix_from_hyper` kernel.
        if !cfg!(sm89)
            && !did_silu_div
            && rows > 64
            && h == 2048
            && cfg.hc_count == 4
            && lr == 256
            && let Qwen4DenseMatrix::Fp8(up_fp8) = &hc.input_mix_up
        {
            let mut slots = fp8_scratch.split_slots_mut(rows, lr, 1)?;
            let (mut x_q, mut x_s) = slots.remove(0);
            let down_in = scratch.hc_down.slice(..rows * lr);
            let mut mixed = scratch.mixed.slice_mut(..rows * h);
            let (inj_logits, inj_w) = if hc.block_inject.is_some() {
                (Some(&scratch.hc_inj_logits), Some(&mut scratch.hc_inj_w))
            } else {
                (None, None)
            };
            if inv_rms_ready {
                let hyper_in = scratch.hyper.slice(..rows * hc_h);
                return ops.hc_up_mix_prefill_mxfp8(
                    stream,
                    &down_in,
                    inj_logits,
                    &mut x_q,
                    &mut x_s,
                    inj_w,
                    &up_fp8.q,
                    &up_fp8.scale,
                    &hyper_in,
                    Some(&hc.hc_norm),
                    Some(&scratch.hc_inv_rms),
                    &mut mixed,
                    rows,
                );
            }
            return ops.hc_up_mix_prefill_mxfp8(
                stream,
                &down_in,
                inj_logits,
                &mut x_q,
                &mut x_s,
                inj_w,
                &up_fp8.q,
                &up_fp8.scale,
                &hn,
                None,
                None,
                &mut mixed,
                rows,
            );
        }

        if !did_silu_div {
            if hc.block_inject.is_some() {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    Some(&scratch.hc_inj_logits),
                    Some(&mut scratch.hc_inj_w),
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_silu_div(
                    stream,
                    &mut scratch.hc_down.slice_mut(..rows * lr),
                    None,
                    None,
                    rows,
                    lr,
                    cfg.hc_count,
                )?;
            }
        }

        // Sub-chunk `input_mix_up` + `hc_mix` at 2048 rows when prefilling 4096-row chunks so
        // `hc_up` (32 MiB) + `hyper_normed` (32 MiB) stay inside Blackwell's 96 MiB L2 instead
        // of spilling 128 MiB to DRAM, while `input_mix_down` keeps full-chunk grid width.
        let hc_sub = if rows > HIGH_HEADROOM_QWEN4_CHUNK {
            HIGH_HEADROOM_QWEN4_CHUNK
        } else {
            rows
        };
        for r0 in (0..rows).step_by(hc_sub) {
            let sub = (rows - r0).min(hc_sub);
            {
                let down_in = scratch.hc_down.slice(r0 * lr..(r0 + sub) * lr);
                let mut up_out = scratch.hc_up.slice_mut(..sub * hc_h);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&hc.input_mix_up, &down_in, &mut up_out)],
                    sub,
                    fp8_scratch,
                )?;
            }
            if inv_rms_ready {
                ops.hc_mix_from_hyper(
                    stream,
                    &scratch.hc_up.slice(..sub * hc_h),
                    &scratch.hyper.slice(r0 * hc_h..(r0 + sub) * hc_h),
                    &hc.hc_norm,
                    &scratch
                        .hc_inv_rms
                        .slice(r0 * cfg.hc_count..(r0 + sub) * cfg.hc_count),
                    &mut scratch.mixed.slice_mut(r0 * h..(r0 + sub) * h),
                    sub,
                    h,
                    cfg.hc_count,
                )?;
            } else {
                ops.hc_mix(
                    stream,
                    &scratch.hc_up.slice(..sub * hc_h),
                    &scratch.hyper_normed.slice(r0 * hc_h..(r0 + sub) * hc_h),
                    &mut scratch.mixed.slice_mut(r0 * h..(r0 + sub) * h),
                    sub,
                    h,
                    cfg.hc_count,
                )?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper forwarding shared linear/ops/fp8 scratch"
    )]
    fn run_hc(
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        hc: &HyperConnectionWeights,
        scratch: &mut Scratch,
        rows: usize,
    ) -> anyhow::Result<()> {
        Self::run_hc_inner(
            linear,
            ops,
            fp8_scratch,
            stream,
            cfg,
            hc,
            scratch,
            rows,
            false,
        )
    }

    /// Read-only target verify forward pass over `rows` (`2..=MAX_QWEN4_VERIFY`) tokens:
    /// leaves live GDN/PLE/QSA-tail states untouched, saves per-token snapshots into `verify.*_hist`,
    /// saves pre-mixer 4-stream hidden states to `mtp.verify_hyper` (when MTP is loaded), records
    /// mean-pooled layer taps into `dflash2.verify_taps` (when DFlash 2 is attached), and computes
    /// logits + argmax for every verify row.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass verify layer sequence keeps CUDA graph capture order explicit"
    )]
    fn forward_verify(
        &mut self,
        rows: usize,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());
        let verify = self
            .verify
            .as_mut()
            .context("verify runtime required for verify")?;

        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut hyper_normed_ready = false;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = if rows == 1 { 1.0 } else { 0.8 };
        let dense_is_fp8 = self
            .weights
            .layers
            .first()
            .is_some_and(|lw| match &lw.attn {
                Qwen4AttnWeights::Linear(g) => g.out_proj.is_fp8(),
                Qwen4AttnWeights::Full(q) => q.o_proj.is_fp8(),
            });
        let attn_prefetch_rate: f32 = if rows == 1 && dense_is_fp8 {
            1.35
        } else {
            prefetch_rate
        };
        let enable_prefetch = !cfg!(sm89) && (1..=MAX_QWEN4_VERIFY).contains(&rows);
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            if let (Some(ple_w), Some(ple_s), Some(ple_hist)) =
                (&lw.ple, &self.ple_states[l], &mut verify.ple_conv_hist)
            {
                run_ple_gather_readonly(
                    &self.ops,
                    &self.stream,
                    &ple_w.ngram_table,
                    self.ple_stage.as_ref(),
                    &self.scratch.token_ids.slice(..rows),
                    &ple_s.token_hist,
                    &ple_w.layer_multipliers,
                    &ple_w.head_vocab_sizes,
                    &ple_w.head_offsets,
                    &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                    Some(&verify.branch_parent_dev),
                    rows,
                    cfg.heads_per_ngram,
                    cfg.ple_head_dim(),
                    eos_i64,
                )?;
                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add_verify(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &ple_s.conv,
                    ple_hist,
                    Some(&verify.branch_parent_dev),
                    rows,
                    hc_h,
                )?;
                hyper_normed_ready = false;
            }

            Self::run_hc_inner(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
            )?;
            if l > 0
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                && let Some(tap_idx) = dflash2.tap_index(l - 1)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.verify_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }

            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            }
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if !gdn_ab_forked {
                                self.linear.gemm_bf16(
                                    &self.stream,
                                    &mut [
                                        Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                        Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                    ],
                                    rows,
                                )?;
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    self.ops.gdn_conv1d_silu_verify(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * conv_dim),
                        &gdn.conv1d,
                        &st.conv,
                        &mut verify.gdn_conv_hist[gdn_idx],
                        &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                        Some(&verify.branch_parent_dev),
                        rows,
                        conv_dim,
                    )?;
                    if gdn_ab_forked {
                        self.stream.wait(&self.join_event)?;
                    }
                    st.recurrent.verify_record(
                        &self.ops,
                        &self.stream,
                        &self.scratch.conv_qkv.slice(..rows * conv_dim),
                        &self.scratch.b_in.slice(..rows * nv),
                        &self.scratch.a_in.slice(..rows * nv),
                        &gdn.a_log,
                        &gdn.dt_bias,
                        &mut verify.gdn_rec_k[gdn_idx],
                        &mut verify.gdn_rec_v[gdn_idx],
                        &mut verify.gdn_rec_db[gdn_idx],
                        &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                        Some(&verify.branch_parent_dev),
                        rows,
                        cfg.linear_num_key_heads,
                        nv,
                    )?;
                    gdn_idx += 1;

                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    {
                        let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let qsa_forked = (1..=MAX_QWEN4_VERIFY).contains(&rows);
                    let fork_idx_proj = qsa_forked
                        && h == 2048
                        && qsa.q_proj.is_nvfp4()
                        && qsa.idx_qk_proj.is_fp8();
                    if fork_idx_proj {
                        if let Qwen4DenseMatrix::Fp8(idx_f) = &qsa.idx_qk_proj {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            let seg = [(
                                idx_f.q.device_ptr(&self.aux_stream).0,
                                idx_f.scale.device_ptr(&self.aux_stream).0,
                                iq_out.device_ptr_mut(&self.aux_stream).0,
                                idx_dim,
                            )];
                            self.ops.linear_fp8_warp_rows(
                                &self.aux_stream,
                                &seg,
                                x.device_ptr(&self.aux_stream).0,
                                rows,
                                h,
                            )?;
                        }
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        self.ops.qsa_indexer_verify(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &st.idx_tail,
                            &mut verify.qsa_idx_tail_hist[qsa_idx],
                            k_comp_ptr,
                            idx_fp8,
                            Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &self.scratch.pos_dev,
                            Some(&verify.branch_parent_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                        )?;
                        self.join_event.record(&self.aux_stream)?;
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if enable_prefetch {
                            prefetch_dense_list(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                    } else {
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }

                        if enable_prefetch {
                            prefetch_dense_list(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        if qsa_forked {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                            let idx_fp8 = st.k_comp_cache.is_fp8();
                            self.ops.qsa_indexer_verify(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.q_idx,
                                &st.idx_tail,
                                &mut verify.qsa_idx_tail_hist[qsa_idx],
                                k_comp_ptr,
                                idx_fp8,
                                Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &self.scratch.pos_dev,
                                Some(&verify.branch_parent_dev),
                                rows,
                                group_budget,
                                self.scratch.max_groups,
                                eps,
                                rope_theta,
                                run_select,
                            )?;
                            self.join_event.record(&self.aux_stream)?;
                        }
                    }
                    st.kv.prep_kv(
                        &self.ops,
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        Some(&verify.branch_parent_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                    // In dense QSA verify (`!run_select`), attention does not read `selected_groups`
                    // or `k_comp_cache`, so defer joining `aux_stream` until after `o_proj` (before
                    // MoE reuses `aux_stream`), hiding `qsa_indexer_update_k_verify` completely.
                    let defer_qsa_join = qsa_forked && !run_select;
                    if qsa_forked && !defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    } else if !qsa_forked {
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        self.ops.qsa_indexer_verify(
                            &self.stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &st.idx_tail,
                            &mut verify.qsa_idx_tail_hist[qsa_idx],
                            k_comp_ptr,
                            idx_fp8,
                            Some(&mut verify.qsa_leaf_k_comp[qsa_idx]),
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &self.scratch.pos_dev,
                            Some(&verify.branch_parent_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                        )?;
                    }
                    qsa_idx += 1;

                    st.kv.attention(
                        &self.ops,
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &self.scratch.selected_groups,
                        self.scratch.qsa_host_stage.as_mut(),
                        self.scratch.qsa_split.as_mut(),
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        Some(&verify.branch_parent_dev),
                        None,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                        !run_select,
                    )?;
                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            self.ops.hc_inject_rms_norm_1p(
                &self.stream,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                &self.scratch.block_out.slice(..rows * h),
                &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                &lw.mlp_hc.hc_norm,
                &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                rows,
                h,
                cfg.hc_count,
                eps,
            )?;

            Self::run_hc_inner(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
            )?;
            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    if rows == 1 {
                        match &next_lw.attn {
                            Qwen4AttnWeights::Linear(g) => {
                                if g.in_proj_qkv.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                            &g.in_proj_z,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                            Qwen4AttnWeights::Full(q) => {
                                if q.q_proj.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                            &q.k_proj,
                                            &q.v_proj,
                                            &q.idx_qk_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                        }
                    } else {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &next_lw.attn_hc.input_mix_down,
                                &next_lw.attn_hc.input_mix_up,
                            ],
                            Pace::Rate(prefetch_rate * 0.75),
                        )?;
                    }
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=MAX_QWEN4_VERIFY).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if let (
                    Qwen4DenseMatrix::Fp8(sg_f),
                    Qwen4DenseMatrix::Fp8(su_f),
                    Qwen4DenseMatrix::Fp8(sd_f),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent FP8 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` so it executes concurrently with `router_proj` + `moe_router`
                    // + routed `experts_gate_up` (+ `experts_down_dedup` in T=8).
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else if let (
                    Qwen4DenseMatrix::Nvfp4(sg_n),
                    Qwen4DenseMatrix::Nvfp4(su_n),
                    Qwen4DenseMatrix::Nvfp4(sd_n),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent NVFP4 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` concurrently with `router_proj` + `moe_router` + routed experts.
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else {
                    if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;
                    if let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                        (&moe.shared_gate_proj, &moe.shared_up_proj)
                        && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                        && h == 2048
                    {
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                            rows,
                            s_inter,
                        )?;
                        fused_shared_swiglu = true;
                    } else {
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                                DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    true,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            let next_norm = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc.hc_norm)
                } else {
                    None
                }
            } else {
                Some(&self.weights.final_hc.hc_norm)
            };
            if let Some(norm_w) = next_norm {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    norm_w,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
            }

            if self.dflash2_slot0_valid
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostLayerHcMean
                && let Some(tap_idx) = dflash2.tap_index(l)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.hc_mean_tap(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &mut dflash2.verify_taps,
                    rows,
                    h,
                    cfg.hc_count,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        // Save pre-mixer 4-stream hidden states for MTP sync after acceptance.
        if let Some(mtp) = &mut self.mtp {
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut mtp.verify_hyper.slice_mut(..rows * hc_h),
            )?;
        }

        // Final HC mixer + batched `lm_head` + batched argmax for all `rows`.
        Self::run_hc_inner(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &self.weights.final_hc,
            &mut self.scratch,
            rows,
            hyper_normed_ready,
        )?;
        if self.dflash2_slot0_valid
            && let Some(dflash2) = &mut self.dflash2
            && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
            && let Some(tap_idx) = dflash2.tap_index(cfg.num_hidden_layers - 1)
        {
            let num_taps = dflash2.weights.target_layer_ids.len();
            self.ops.copy_tap(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &mut dflash2.verify_taps,
                rows,
                h,
                num_taps,
                tap_idx,
            )?;
        }
        let did_fused = if fused_argmax {
            let hidden_all = self.scratch.mixed.slice(..rows * h);
            let mut preds = verify.verify_preds.slice_mut(..rows);
            self.linear.lm_head_argmax(
                &self.stream,
                &self.ops,
                &self.weights.lm_head,
                &hidden_all,
                &mut self.scratch.argmax_vals,
                &mut self.scratch.argmax_idxs,
                &mut preds,
                rows,
            )?
        } else {
            false
        };
        if !did_fused {
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = verify.verify_logits.slice_mut(..rows * cfg.vocab_size);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &hidden_all,
                        &mut logits_all,
                    )],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            if fused_argmax {
                self.ops.argmax_bf16_rows(
                    &self.stream,
                    &verify.verify_logits.slice(..rows * cfg.vocab_size),
                    &mut verify.verify_preds.slice_mut(..rows),
                    rows,
                    cfg.vocab_size,
                )?;
            } else {
                self.sample.run_bf16(
                    &self.stream,
                    &verify.verify_logits.slice(..rows * cfg.vocab_size),
                    cfg.vocab_size,
                    cfg.vocab_size,
                    0.0,
                    &mut self.sample_bufs,
                    &mut verify.verify_sample_out.slice_mut(..rows),
                )?;
            }
        }
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        self.forward_chunk_mm(rows, compute_logits, run_select, fused_argmax, &[], None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass layer sequence keeps CUDA graph capture order explicit"
    )]
    fn forward_chunk_mm(
        &mut self,
        rows: usize,
        compute_logits: bool,
        run_select: bool,
        fused_argmax: bool,
        visuals: &[(usize, CudaView<'_, bf16>, usize)],
        mrope: Option<MropeChunk<'_>>,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());

        // Overlap host-mapped PLE gather on `aux_stream` during layer 0 in prefill
        // (`rows > MAX_QWEN4_VERIFY`), hiding PCIe gather latency completely behind layer 0
        // (`aux_stream` is unused for `rows > MAX_QWEN4_VERIFY`).
        let mut ple_forked_layer: Option<usize> = None;
        if rows > MAX_QWEN4_VERIFY && !self.has_mmap_ple() {
            for l in 1..cfg.num_hidden_layers {
                if let (Some(ple_w), Some(ple_s)) =
                    (&self.weights.layers[l].ple, &mut self.ple_states[l])
                {
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    run_ple_gather(
                        &self.ops,
                        &self.aux_stream,
                        &ple_w.ngram_table,
                        self.ple_stage.as_ref(),
                        &self.scratch.token_ids.slice(..rows),
                        &mut ple_s.token_hist,
                        &ple_w.layer_multipliers,
                        &ple_w.head_vocab_sizes,
                        &ple_w.head_offsets,
                        &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                        rows,
                        cfg.heads_per_ngram,
                        cfg.ple_head_dim(),
                        eos_i64,
                    )?;
                    self.join_event.record(&self.aux_stream)?;
                    ple_forked_layer = Some(l);
                    break;
                }
            }
        }

        // 1. Token embedding + 4-stream expansion into `scratch.hyper` (+ optional visual scatter).
        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;
        for &(dst_row, ref emb, count) in visuals {
            self.ops.scatter_hyper(
                &self.stream,
                emb,
                &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                dst_row,
                count,
                h,
                cfg.hc_count,
            )?;
        }

        // 2. 40 decoder layers.
        let mut hyper_normed_ready = false;
        let mut hyper_prequant_ready = false;
        let mut hyper_inj_ready = false;
        let mut hyper_inv_rms_ready = false;
        let fuse_hc_prefill = rows > 32 && h == 2048 && cfg.hc_count == 4;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = if rows == 1 { 1.0 } else { 0.8 };
        let dense_is_fp8 = self
            .weights
            .layers
            .first()
            .is_some_and(|lw| match &lw.attn {
                Qwen4AttnWeights::Linear(g) => g.out_proj.is_fp8(),
                Qwen4AttnWeights::Full(q) => q.o_proj.is_fp8(),
            });
        let attn_prefetch_rate: f32 = if rows == 1 && dense_is_fp8 {
            1.35
        } else {
            prefetch_rate
        };
        let enable_prefetch = !cfg!(sm89) && (1..=8).contains(&rows);
        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            // Optional PLE layer (layer 1).
            if let (Some(ple_w), Some(ple_s)) = (&lw.ple, &mut self.ple_states[l]) {
                if ple_forked_layer == Some(l) {
                    self.stream.wait(&self.join_event)?;
                } else {
                    let active_stage = if self.ple_stage_slot == 0 {
                        self.ple_stage.as_ref()
                    } else {
                        self.ple_stage_alt.as_ref()
                    };
                    run_ple_gather(
                        &self.ops,
                        &self.stream,
                        &ple_w.ngram_table,
                        active_stage,
                        &self.scratch.token_ids.slice(..rows),
                        &mut ple_s.token_hist,
                        &ple_w.layer_multipliers,
                        &ple_w.head_vocab_sizes,
                        &ple_w.head_offsets,
                        &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                        rows,
                        cfg.heads_per_ngram,
                        cfg.ple_head_dim(),
                        eos_i64,
                    )?;
                    if active_stage.is_some() && rows > MAX_QWEN4_VERIFY {
                        self.ple_stage_done[self.ple_stage_slot].record(&self.stream)?;
                    }
                }

                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }

                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_dilated_conv_add(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &ple_w.conv1d,
                    &mut ple_s.conv,
                    rows,
                    hc_h,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            // Attention Hyper-Connection pre-mix.
            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
                hyper_prequant_ready,
                hyper_inj_ready,
                hyper_inv_rms_ready,
            )?;
            if l > 0
                && let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                && let Some(tap_idx) = dflash2.tap_index(l - 1)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }

            // Attention block: Gated DeltaNet or Qwen Sparse Attention.
            match (&lw.attn, &mut self.layers[l]) {
                (Qwen4AttnWeights::Linear(gdn), LayerState::Linear(st)) => {
                    let use_fused_gdn = rows == 1
                        && cfg.linear_key_head_dim == 128
                        && cfg.linear_value_head_dim == 128
                        && matches!(
                            st.recurrent,
                            GdnRecurrentBuf::U16 { .. } | GdnRecurrentBuf::Fp8(_)
                        );
                    let fuse_gdn_ba = use_fused_gdn
                        && h == 2048
                        && (gdn.in_proj_qkv.as_bf16().is_none()
                            || gdn.in_proj_z.as_bf16().is_none());
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            if !fuse_gdn_ba && (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            }
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if !fuse_gdn_ba && !gdn_ab_forked {
                                self.linear.gemm_bf16(
                                    &self.stream,
                                    &mut [
                                        Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                        Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                    ],
                                    rows,
                                )?;
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list_with_extra(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    if use_fused_gdn {
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        let x_mixed_slice = self.scratch.mixed.slice(..h);
                        let fused_ba =
                            fuse_gdn_ba.then_some((&x_mixed_slice, &gdn.in_proj_b, &gdn.in_proj_a));
                        match &mut st.recurrent {
                            GdnRecurrentBuf::U16 {
                                buf: state_u16,
                                is_bf16,
                            } => {
                                self.ops.gdn_fused_step_u16(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..conv_dim),
                                    &gdn.conv1d,
                                    &mut st.conv,
                                    &self.scratch.b_in.slice(..nv),
                                    &self.scratch.a_in.slice(..nv),
                                    fused_ba,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &self.scratch.z_or_q.slice(..v_dim),
                                    &gdn.norm,
                                    state_u16,
                                    &mut self.scratch.core_or_gate.slice_mut(..v_dim),
                                    &mut self.scratch.normed_or_attn.slice_mut(..v_dim),
                                    &mut self.scratch.gdn_qk_done,
                                    &mut self.scratch.gdn_head_done,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    eps,
                                    cfg.linear_gate_is_sigmoid(),
                                    *is_bf16,
                                )?;
                            }
                            GdnRecurrentBuf::Fp8(state_fp8) => {
                                self.ops.gdn_fused_step_fp8(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..conv_dim),
                                    &gdn.conv1d,
                                    &mut st.conv,
                                    &self.scratch.b_in.slice(..nv),
                                    &self.scratch.a_in.slice(..nv),
                                    fused_ba,
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &self.scratch.z_or_q.slice(..v_dim),
                                    &gdn.norm,
                                    state_fp8,
                                    &mut self.scratch.core_or_gate.slice_mut(..v_dim),
                                    &mut self.scratch.normed_or_attn.slice_mut(..v_dim),
                                    &mut self.scratch.gdn_qk_done,
                                    &mut self.scratch.gdn_head_done,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    eps,
                                    cfg.linear_gate_is_sigmoid(),
                                )?;
                            }
                            GdnRecurrentBuf::F32(_) => unreachable!("checked by matches!"),
                        }
                        let x_out = self.scratch.normed_or_attn.slice(..v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            1,
                            &mut self.fp8_scratch,
                        )?;
                    } else {
                        // Sub-chunk `conv1d + gdn_chunk64` at 2048 rows when prefilling 4096-row
                        // chunks so `conv_qkv` (32 MiB) and GDN chunk intermediates (~48 MiB)
                        // remain L2-resident; `2048 % 64 == 0` preserves exact chunk-64 boundaries
                        // and sequential `conv`/`recurrent` state carry.
                        let gdn_sub = if rows > HIGH_HEADROOM_QWEN4_CHUNK {
                            HIGH_HEADROOM_QWEN4_CHUNK
                        } else {
                            rows
                        };
                        let mut waited_ab = false;
                        for r0 in (0..rows).step_by(gdn_sub) {
                            let sub = (rows - r0).min(gdn_sub);
                            self.ops.gdn_conv1d_silu(
                                &self.stream,
                                &self.scratch.qkv.slice(r0 * conv_dim..(r0 + sub) * conv_dim),
                                &gdn.conv1d,
                                &mut st.conv,
                                &mut self.scratch.conv_qkv.slice_mut(..sub * conv_dim),
                                sub,
                                conv_dim,
                            )?;
                            if gdn_ab_forked && !waited_ab {
                                self.stream.wait(&self.join_event)?;
                                waited_ab = true;
                            }
                            if sub >= 64 {
                                st.recurrent.prefill_chunk64(
                                    &self.ops,
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..sub * conv_dim),
                                    &self.scratch.b_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &self.scratch.a_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &mut self
                                        .scratch
                                        .core_or_gate
                                        .slice_mut(r0 * v_dim..(r0 + sub) * v_dim),
                                    &mut self.scratch.gdn_chunk,
                                    sub,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            } else {
                                st.recurrent.recurrence(
                                    &self.ops,
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..sub * conv_dim),
                                    &self.scratch.b_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &self.scratch.a_in.slice(r0 * nv..(r0 + sub) * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    &mut self
                                        .scratch
                                        .core_or_gate
                                        .slice_mut(r0 * v_dim..(r0 + sub) * v_dim),
                                    sub,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            }
                        }
                        if !cfg!(sm89)
                            && rows > 32
                            && self.linear.supports_mxfp8_prequant()
                            && gdn.out_proj.is_fp8()
                        {
                            let mut slots = self.fp8_scratch.split_slots_mut(rows, v_dim, 1)?;
                            let (xq, xs) = &mut slots[0];
                            self.ops.rms_norm_gated_mxfp8(
                                &self.stream,
                                &self.scratch.core_or_gate.slice(..rows * v_dim),
                                &self.scratch.z_or_q.slice(..rows * v_dim),
                                &gdn.norm,
                                xq,
                                xs,
                                rows * nv,
                                eps,
                                cfg.linear_gate_is_sigmoid(),
                            )?;
                            drop(slots);
                            let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                            self.linear.run_quantized(
                                &self.stream,
                                &gdn.out_proj,
                                &mut out_b,
                                rows,
                                &self.fp8_scratch,
                            )?;
                        } else {
                            self.ops.rms_norm_gated(
                                &self.stream,
                                &self.scratch.core_or_gate.slice(..rows * v_dim),
                                &self.scratch.z_or_q.slice(..rows * v_dim),
                                &gdn.norm,
                                &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                                rows * nv,
                                eps,
                                cfg.linear_gate_is_sigmoid(),
                            )?;
                            {
                                let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                                let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                                self.linear.run(
                                    &self.stream,
                                    &self.ops,
                                    &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                                    rows,
                                    &mut self.fp8_scratch,
                                )?;
                            }
                        }
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerState::Full(st)) => {
                    let score_groups = if rows > 8 {
                        ((self.pos + rows) / 4).clamp(1, self.scratch.max_groups)
                    } else {
                        self.scratch.max_groups
                    };
                    let fork_idx_proj = (1..=8).contains(&rows)
                        && h == 2048
                        && qsa.q_proj.is_nvfp4()
                        && qsa.idx_qk_proj.is_fp8();
                    let mut defer_qsa_join = false;
                    if fork_idx_proj {
                        if let Qwen4DenseMatrix::Fp8(idx_f) = &qsa.idx_qk_proj {
                            self.fork_event.record(&self.stream)?;
                            self.aux_stream.wait(&self.fork_event)?;
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            let seg = [(
                                idx_f.q.device_ptr(&self.aux_stream).0,
                                idx_f.scale.device_ptr(&self.aux_stream).0,
                                iq_out.device_ptr_mut(&self.aux_stream).0,
                                idx_dim,
                            )];
                            self.ops.linear_fp8_warp_rows(
                                &self.aux_stream,
                                &seg,
                                x.device_ptr(&self.aux_stream).0,
                                rows,
                                h,
                            )?;
                        }
                        let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                        let idx_fp8 = st.k_comp_cache.is_fp8();
                        if run_select {
                            self.ops.qsa_indexer_mrope_raw(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.q_idx,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &self.scratch.pos_dev,
                                mrope,
                                rows,
                                group_budget,
                                score_groups,
                                eps,
                                rope_theta,
                                true,
                            )?;
                        } else {
                            self.ops.qsa_indexer_update_k_only_mrope_raw(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_k_norm,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &self.scratch.pos_dev,
                                mrope,
                                rows,
                                eps,
                                rope_theta,
                            )?;
                            defer_qsa_join = true;
                        }
                        self.join_event.record(&self.aux_stream)?;
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }
                        if enable_prefetch {
                            prefetch_dense_list_with_extra(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        st.kv.prep_kv_mrope(
                            &self.ops,
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * q_dim * 2),
                            &self.scratch.k_proj.slice(..rows * kv_dim),
                            &self.scratch.v_proj.slice(..rows * kv_dim),
                            &qsa.q_norm,
                            &qsa.k_norm,
                            &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                            &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                            &self.scratch.pos_dev,
                            None,
                            mrope,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            eps,
                            rope_theta,
                        )?;
                        if !defer_qsa_join {
                            self.stream.wait(&self.join_event)?;
                        }
                    } else {
                        {
                            let x = self.scratch.mixed.slice(..rows * h);
                            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                        }

                        if enable_prefetch {
                            prefetch_dense_list_with_extra(
                                &self.linear.linear,
                                &self.stream,
                                &[
                                    &qsa.o_proj,
                                    &lw.mlp_hc.input_mix_down,
                                    &lw.mlp_hc.input_mix_up,
                                ],
                                (rows == 1).then_some(&lw.moe.gate as &dyn Prefetch),
                                Pace::Rate(attn_prefetch_rate),
                            )?;
                            prefetch_active = true;
                        }
                        let fused_prep_idx =
                            !run_select && (1..=8).contains(&rows) && mrope.is_none();
                        if fused_prep_idx
                            && let QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s } = &mut st.kv
                        {
                            let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                            let idx_fp8 = st.k_comp_cache.is_fp8();
                            self.ops.qsa_prep_kv_idx_k_fp8_raw(
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &qsa.idx_k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                k_q,
                                k_s,
                                v_q,
                                v_s,
                                &mut st.idx_tail,
                                k_comp_ptr,
                                idx_fp8,
                                &self.scratch.pos_dev,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                        } else {
                            let qsa_forked = (1..=8).contains(&rows);
                            if qsa_forked {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                let k_comp_ptr =
                                    st.k_comp_cache.device_ptr_mut_u64(&self.aux_stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                if run_select {
                                    self.ops.qsa_indexer_mrope_raw(
                                        &self.aux_stream,
                                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                                        &qsa.idx_q_norm,
                                        &qsa.idx_k_norm,
                                        &mut self.scratch.q_idx,
                                        &mut st.idx_tail,
                                        k_comp_ptr,
                                        idx_fp8,
                                        &mut self.scratch.selected_groups,
                                        &mut self.scratch.idx_scores,
                                        &self.scratch.pos_dev,
                                        mrope,
                                        rows,
                                        group_budget,
                                        score_groups,
                                        eps,
                                        rope_theta,
                                        true,
                                    )?;
                                } else {
                                    self.ops.qsa_indexer_update_k_only_mrope_raw(
                                        &self.aux_stream,
                                        &self.scratch.idx_qk.slice(..rows * idx_dim),
                                        &qsa.idx_k_norm,
                                        &mut st.idx_tail,
                                        k_comp_ptr,
                                        idx_fp8,
                                        &self.scratch.pos_dev,
                                        mrope,
                                        rows,
                                        eps,
                                        rope_theta,
                                    )?;
                                    defer_qsa_join = true;
                                }
                                self.join_event.record(&self.aux_stream)?;
                            }
                            st.kv.prep_kv_mrope(
                                &self.ops,
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                &self.scratch.pos_dev,
                                None,
                                mrope,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                            if qsa_forked && !defer_qsa_join {
                                self.stream.wait(&self.join_event)?;
                            } else if !qsa_forked && run_select {
                                let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                self.ops.qsa_indexer_mrope_raw(
                                    &self.stream,
                                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                                    &qsa.idx_q_norm,
                                    &qsa.idx_k_norm,
                                    &mut self.scratch.q_idx,
                                    &mut st.idx_tail,
                                    k_comp_ptr,
                                    idx_fp8,
                                    &mut self.scratch.selected_groups,
                                    &mut self.scratch.idx_scores,
                                    &self.scratch.pos_dev,
                                    mrope,
                                    rows,
                                    group_budget,
                                    score_groups,
                                    eps,
                                    rope_theta,
                                    true,
                                )?;
                            } else if !qsa_forked {
                                let k_comp_ptr = st.k_comp_cache.device_ptr_mut_u64(&self.stream);
                                let idx_fp8 = st.k_comp_cache.is_fp8();
                                self.ops.qsa_indexer_update_k_only_mrope_raw(
                                    &self.stream,
                                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                                    &qsa.idx_k_norm,
                                    &mut st.idx_tail,
                                    k_comp_ptr,
                                    idx_fp8,
                                    &self.scratch.pos_dev,
                                    mrope,
                                    rows,
                                    eps,
                                    rope_theta,
                                )?;
                            }
                        }
                    }
                    st.kv.attention(
                        &self.ops,
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        &self.scratch.selected_groups,
                        self.scratch.qsa_host_stage.as_mut(),
                        self.scratch.qsa_split.as_mut(),
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        &self.scratch.pos_dev,
                        None,
                        (rows > 8).then_some(self.pos),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                        !run_select,
                    )?;
                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if defer_qsa_join {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and state types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            // Fused Attention Hyper-Connection residual injection + MLP HC RMSNorm
            // (+ MXFP8 quant + block_inject in prefill when `rows > 32`).
            let (mlp_prequant, mlp_inj_ready, mlp_inv_rms_ready) = if fuse_hc_prefill {
                let want_quant =
                    self.linear.supports_mxfp8_prequant() && lw.mlp_hc.input_mix_down.is_fp8();
                let skip_hn =
                    !cfg!(sm89) && want_quant && rows > 64 && lw.mlp_hc.block_inject.is_some();
                if want_quant {
                    let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                    let (xq, xs) = &mut slots[0];
                    let inj = lw
                        .mlp_hc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        (!skip_hn).then_some(&mut hn_slice),
                        skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                        Some((xq, xs)),
                        inj,
                        rows,
                        eps,
                    )?;
                    (true, lw.mlp_hc.block_inject.is_some(), skip_hn)
                } else {
                    let inj = lw
                        .mlp_hc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        Some(&mut hn_slice),
                        None,
                        None,
                        inj,
                        rows,
                        eps,
                    )?;
                    (false, lw.mlp_hc.block_inject.is_some(), false)
                }
            } else {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    &lw.mlp_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                (false, false, false)
            };

            // MLP Hyper-Connection pre-mix (norm already computed above).
            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
                mlp_prequant,
                mlp_inj_ready,
                mlp_inv_rms_ready,
            )?;
            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    if rows == 1 {
                        match &next_lw.attn {
                            Qwen4AttnWeights::Linear(g) => {
                                if g.in_proj_qkv.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                            &g.in_proj_z,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &g.in_proj_qkv,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                            Qwen4AttnWeights::Full(q) => {
                                if q.q_proj.is_nvfp4() {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                            &q.k_proj,
                                            &q.v_proj,
                                            &q.idx_qk_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                } else {
                                    prefetch_dense_list(
                                        &self.linear.linear,
                                        &self.stream,
                                        &[
                                            &next_lw.attn_hc.input_mix_down,
                                            &next_lw.attn_hc.input_mix_up,
                                            &q.q_proj,
                                        ],
                                        Pace::Rate(prefetch_rate * 0.85),
                                    )?;
                                }
                            }
                        }
                    } else {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &next_lw.attn_hc.input_mix_down,
                                &next_lw.attn_hc.input_mix_up,
                            ],
                            Pace::Rate(prefetch_rate * 0.75),
                        )?;
                    }
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            // MoE: router + shared expert + NVFP4 routed experts.
            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=MAX_QWEN4_VERIFY).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if let (
                    Qwen4DenseMatrix::Fp8(sg_f),
                    Qwen4DenseMatrix::Fp8(su_f),
                    Qwen4DenseMatrix::Fp8(sd_f),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent FP8 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` so it executes concurrently with `router_proj` + `moe_router`
                    // + routed `experts_gate_up` (+ `experts_down_dedup` in T=8).
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else if let (
                    Qwen4DenseMatrix::Nvfp4(sg_n),
                    Qwen4DenseMatrix::Nvfp4(su_n),
                    Qwen4DenseMatrix::Nvfp4(sd_n),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                    && h == 2048
                    && s_inter == 512
                {
                    // Fork the independent NVFP4 shared expert (`gate_up_swiglu` + `down`) onto
                    // `aux_stream` concurrently with `router_proj` + `moe_router` + routed experts.
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;

                    if !use_nvfp4_dedup
                        && rows <= 8
                        && cfg.num_experts == 256
                        && cfg.num_experts_per_tok <= 16
                    {
                        self.ops.moe_router_gemv_top8_bf16(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.router_done,
                            rows,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                        if use_nvfp4_dedup {
                            self.ops.moe_router_dedup_256(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                &mut self.scratch.moe_dedup_meta,
                                &mut self.scratch.moe_dedup_count,
                                rows,
                                cfg.norm_topk_prob,
                            )?;
                        } else {
                            self.ops.moe_router(
                                &self.stream,
                                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                                &mut self.scratch.topk_ids,
                                &mut self.scratch.topk_weights,
                                rows,
                                cfg.num_experts,
                                cfg.num_experts_per_tok,
                                cfg.norm_topk_prob,
                            )?;
                        }
                    }
                    did_router = true;
                } else {
                    if (1..=MAX_QWEN4_VERIFY).contains(&rows) && h == 2048 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;
                    if let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                        (&moe.shared_gate_proj, &moe.shared_up_proj)
                        && (1..=MAX_QWEN4_VERIFY).contains(&rows)
                        && h == 2048
                    {
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                            rows,
                            s_inter,
                        )?;
                        fused_shared_swiglu = true;
                    } else {
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                                DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    false,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            // MLP Hyper-Connection residual injection (fused with next sublayer norm + prefill
            // MXFP8 quant + block_inject when possible).
            let final_tap_needed = self.dflash2.as_ref().is_some_and(|d| {
                d.weights.feature_source == Dflash2FeatureSource::PostNextHcMix
                    && d.tap_index(cfg.num_hidden_layers - 1).is_some()
            });
            let next_hc = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                }
            } else if compute_logits && (rows == 1 || final_tap_needed) {
                Some(&self.weights.final_hc)
            } else {
                None
            };
            if let Some(nhc) = next_hc {
                if fuse_hc_prefill {
                    let want_quant =
                        self.linear.supports_mxfp8_prequant() && nhc.input_mix_down.is_fp8();
                    let skip_hn =
                        !cfg!(sm89) && want_quant && rows > 64 && nhc.block_inject.is_some();
                    let inj = nhc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    if want_quant {
                        let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                        let (xq, xs) = &mut slots[0];
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            (!skip_hn).then_some(&mut hn_slice),
                            skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                            Some((xq, xs)),
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = true;
                        hyper_inv_rms_ready = skip_hn;
                    } else {
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            Some(&mut hn_slice),
                            None,
                            None,
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = false;
                        hyper_inv_rms_ready = false;
                    }
                    hyper_inj_ready = nhc.block_inject.is_some();
                } else {
                    self.ops.hc_inject_rms_norm_1p(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &nhc.hc_norm,
                        &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                        rows,
                        h,
                        cfg.hc_count,
                        eps,
                    )?;
                    hyper_prequant_ready = false;
                    hyper_inj_ready = false;
                    hyper_inv_rms_ready = false;
                }
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            if let Some(dflash2) = &mut self.dflash2
                && dflash2.weights.feature_source == Dflash2FeatureSource::PostLayerHcMean
                && let Some(tap_idx) = dflash2.tap_index(l)
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.hc_mean_tap(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    cfg.hc_count,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        let final_tap_idx = self.dflash2.as_ref().and_then(|d| {
            (d.weights.feature_source == Dflash2FeatureSource::PostNextHcMix)
                .then(|| d.tap_index(cfg.num_hidden_layers - 1))
                .flatten()
        });

        // 3. Final hyper-connection mixer + LM head on the last row when requested.
        let mut last_row_in_mixed0 = false;
        if compute_logits || final_tap_idx.is_some() {
            if rows > 1 && final_tap_idx.is_none() {
                // Only the final row is needed by `lm_head`: normalize `hyper[rows - 1]` into
                // `hyper_normed[0]` (leaving `scratch.hyper` untouched for post-prefill MTP sync!)
                // and run `final_hc` on 1 row instead of 4096.
                let last_hc_start = (rows - 1) * hc_h;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self
                        .scratch
                        .hyper
                        .slice(last_hc_start..last_hc_start + hc_h),
                    &self.weights.final_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..hc_h),
                    cfg.hc_count,
                    h,
                    eps,
                )?;
                Self::run_hc_inner_with_state(
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.stream,
                    cfg,
                    &self.weights.final_hc,
                    &mut self.scratch,
                    1,
                    true,
                    false,
                    false,
                    false,
                )?;
                last_row_in_mixed0 = true;
            } else {
                Self::run_hc_inner_with_state(
                    &self.linear,
                    &self.ops,
                    &mut self.fp8_scratch,
                    &self.stream,
                    cfg,
                    &self.weights.final_hc,
                    &mut self.scratch,
                    rows,
                    hyper_normed_ready,
                    hyper_prequant_ready,
                    hyper_inj_ready,
                    hyper_inv_rms_ready,
                )?;
            }
            if let Some(tap_idx) = final_tap_idx
                && let Some(dflash2) = &mut self.dflash2
            {
                let num_taps = dflash2.weights.target_layer_ids.len();
                self.ops.copy_tap(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &mut dflash2.prefill_taps,
                    rows,
                    h,
                    num_taps,
                    tap_idx,
                )?;
            }
        }
        if compute_logits {
            let last_start = if last_row_in_mixed0 {
                0
            } else {
                (rows - 1) * h
            };
            let last_hidden = self.scratch.mixed.slice(last_start..last_start + h);
            let did_fused = if fused_argmax {
                self.linear.lm_head_argmax(
                    &self.stream,
                    &self.ops,
                    &self.weights.lm_head,
                    &last_hidden,
                    &mut self.scratch.argmax_vals,
                    &mut self.scratch.argmax_idxs,
                    &mut self.scratch.next_token,
                    1,
                )?
            } else {
                false
            };
            if !did_fused {
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &last_hidden,
                        &mut self.scratch.logits,
                    )],
                    1,
                    &mut self.fp8_scratch,
                )?;
                self.ops.argmax_bf16(
                    &self.stream,
                    &self.scratch.logits,
                    &mut self.scratch.next_token,
                    cfg.vocab_size,
                )?;
            }
        }

        // Advance device position counter.
        self.ops.add_i32(
            &self.stream,
            &mut self.scratch.pos_dev,
            i32::try_from(rows)?,
        )?;
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }
        Ok(())
    }

    /// Reserves multi-slot KV/GDN/PLE caches and device pointer tables for concurrent batched
    /// decoding up to `max_batch` sequences (`1..=MAX_QWEN4_BATCH`).
    ///
    /// Slot `0` reuses the primary model state; extra slots `1..max_batch` are allocated lazily
    /// so single-stream runs incur zero extra VRAM.
    ///
    /// # Errors
    ///
    /// Returns an error if `max_batch` is out of `1..=MAX_QWEN4_BATCH` or CUDA allocations fail.
    pub fn reserve_batch(&mut self, max_batch: usize) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&max_batch),
            "reserve_batch requires max_batch in 1..={MAX_QWEN4_BATCH}, got {max_batch}"
        );
        if self
            .batch
            .as_ref()
            .is_some_and(|b| b.max_batch >= max_batch)
        {
            return Ok(());
        }
        let need_rows = max_batch.max(MAX_QWEN4_VERIFY);
        let need_split_rows = (max_batch * Qwen4Ops::batch_qsa_splits(max_batch))
            .div_ceil(QsaSplitScratch::SPLITS)
            .max(MAX_QWEN4_VERIFY);
        if self.kv_mode != Qwen4KvMode::Bf16
            && self
                .scratch
                .qsa_split
                .as_ref()
                .is_none_or(|s| s.max_rows() < need_split_rows)
        {
            self.scratch.qsa_split = Some(QsaSplitScratch::new(
                &self.stream,
                need_split_rows,
                self.config.num_attention_heads,
                self.config.head_dim,
            )?);
        }
        let argmax_need = need_rows * self.config.vocab_size.div_ceil(16);
        if self.scratch.argmax_vals.len() < argmax_need {
            self.scratch.argmax_vals = self.stream.alloc_zeros::<f32>(argmax_need)?;
            self.scratch.argmax_idxs = self.stream.alloc_zeros::<i32>(argmax_need)?;
        }
        let mut extra_slots = self.batch.take().map(|b| b.extra_slots).unwrap_or_default();
        while 1 + extra_slots.len() < max_batch {
            extra_slots.push(ExtraSlotState::alloc(
                &self.stream,
                &self.config,
                &self.weights,
                self.capacity,
                self.kv_mode,
                self.gdn_state_mode,
                self.indexer_mode,
                self.kv_pools.as_ref(),
            )?);
        }
        let tables = BatchRuntime::build_ptr_tables(
            &self.stream,
            &self.layers,
            &self.ple_states,
            &extra_slots,
        )?;
        self.batch = Some(BatchRuntime {
            max_batch,
            extra_slots,
            slot_ids_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            positions_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            rope_deltas_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            next_tokens_dev: self.stream.alloc_zeros::<u32>(MAX_QWEN4_BATCH)?,
            batch_logits: None,
            batch_sample_out: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            layer_ptrs: tables.layers,
            ple_hist_ptrs: tables.ple_hist,
            ple_conv_ptrs: tables.ple_conv,
            graphs: GraphCache::default(),
            spec: None,
        });
        Ok(())
    }

    /// Reserves per-slot MTP KV caches and batched speculative verification/commit buffers for
    /// [`Self::step_batch_spec`] across up to `max_batch` streams and `max_draft` draft tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if bundled MTP is unavailable, `max_batch * (max_draft + 1)` exceeds
    /// [`MAX_QWEN4_BATCH_VERIFY`], or any CUDA allocation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates per-slot MTP caches, verify rollback buffers, and commit pointer tables"
    )]
    pub fn reserve_batch_spec(&mut self, max_batch: usize, max_draft: usize) -> anyhow::Result<()> {
        ensure!(
            self.mtp.is_some() && self.weights.mtp.is_some(),
            "reserve_batch_spec requires bundled MTP weights"
        );
        ensure!(
            (1..=MAX_QWEN4_DRAFT).contains(&max_draft),
            "reserve_batch_spec requires max_draft in 1..={MAX_QWEN4_DRAFT}, got {max_draft}"
        );
        let max_verify_rows = max_batch * (max_draft + 1);
        ensure!(
            max_verify_rows <= MAX_QWEN4_BATCH_VERIFY,
            "reserve_batch_spec batch={max_batch} x w={} = {max_verify_rows} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})",
            max_draft + 1
        );
        self.reserve_batch(max_batch)?;
        if self
            .batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .is_some_and(|s| {
                s.max_verify_rows >= max_verify_rows && 1 + s.extra_mtp.len() >= max_batch
            })
        {
            return Ok(());
        }

        let need_split_rows = (max_verify_rows * Qwen4Ops::batch_qsa_splits(max_verify_rows))
            .div_ceil(QsaSplitScratch::SPLITS)
            .max(MAX_QWEN4_VERIFY);
        if self.kv_mode != Qwen4KvMode::Bf16
            && self
                .scratch
                .qsa_split
                .as_ref()
                .is_none_or(|s| s.max_rows() < need_split_rows)
        {
            self.scratch.qsa_split = Some(QsaSplitScratch::new(
                &self.stream,
                need_split_rows,
                self.config.num_attention_heads,
                self.config.head_dim,
            )?);
        }
        let argmax_need = max_verify_rows * self.config.vocab_size.div_ceil(16);
        if self.scratch.argmax_vals.len() < argmax_need {
            self.scratch.argmax_vals = self.stream.alloc_zeros::<f32>(argmax_need)?;
            self.scratch.argmax_idxs = self.stream.alloc_zeros::<i32>(argmax_need)?;
        }

        let cfg = &self.config;
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg.linear_conv_dim();
        let nk = cfg.linear_num_key_heads;
        let nv = cfg.linear_num_value_heads;
        let lookup_enabled = self
            .mtp
            .as_ref()
            .is_some_and(|m| m.prompt_lookup.is_enabled());

        let mut extra_mtp = Vec::with_capacity(max_batch.saturating_sub(1));
        for _ in 1..max_batch {
            extra_mtp.push(ExtraMtpSlot {
                state: QsaState::alloc(
                    &self.stream,
                    self.capacity,
                    cfg,
                    self.kv_mode,
                    self.indexer_mode,
                    self.kv_pools.as_ref(),
                )?,
                idx_tail_post0: self.stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
                last_target_hyper: self.stream.alloc_zeros::<bf16>(hc_h)?,
                pos: 0,
                prompt_lookup: PromptLookup::new(lookup_enabled),
            });
        }

        // Build MTP QSA pointer table covering slot 0 (`self.mtp.state`) + `extra_mtp[0..]`.
        let mtp0 = self.mtp.as_ref().expect("checked is_some");
        let is_bf16 = matches!(mtp0.state.kv, QsaKvCache::Bf16 { .. });
        let is_nvfp4 = matches!(mtp0.state.kv, QsaKvCache::Nvfp4Host { .. });
        let mut tails = Vec::with_capacity(max_batch);
        let mut tails_post0 = Vec::with_capacity(max_batch);
        let mut last_hypers = Vec::with_capacity(max_batch);
        let mut kcomps = Vec::with_capacity(max_batch);
        let mut k_or_kq = Vec::with_capacity(max_batch);
        let mut v_or_ks = Vec::with_capacity(max_batch);
        let mut v_quant_ptrs = Vec::with_capacity(max_batch);
        let mut v_scale_ptrs = Vec::with_capacity(max_batch);
        for s in 0..max_batch {
            let (st, tail_post0_ptr, last_hyper_ptr) = if s == 0 {
                (
                    &mtp0.state,
                    mtp0.idx_tail_post0.device_ptr(&self.stream).0,
                    mtp0.last_target_hyper.device_ptr(&self.stream).0,
                )
            } else {
                let em = &extra_mtp[s - 1];
                (
                    &em.state,
                    em.idx_tail_post0.device_ptr(&self.stream).0,
                    em.last_target_hyper.device_ptr(&self.stream).0,
                )
            };
            tails.push(st.idx_tail.device_ptr(&self.stream).0);
            tails_post0.push(tail_post0_ptr);
            last_hypers.push(last_hyper_ptr);
            kcomps.push(st.k_comp_cache.device_ptr_u64(&self.stream));
            match &st.kv {
                QsaKvCache::Bf16 { k, v } => {
                    k_or_kq.push(k.device_ptr(&self.stream).0);
                    v_or_ks.push(v.device_ptr(&self.stream).0);
                }
                QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s }
                | QsaKvCache::Fp8Host { k_q, k_s, v_q, v_s }
                | QsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                    k_or_kq.push(k_q.device_ptr(&self.stream).0);
                    v_or_ks.push(k_s.device_ptr(&self.stream).0);
                    v_quant_ptrs.push(v_q.device_ptr(&self.stream).0);
                    v_scale_ptrs.push(v_s.device_ptr(&self.stream).0);
                }
            }
        }
        let mtp_idx_tail_ptrs = self.stream.clone_htod(&tails)?;
        let mtp_idx_tail_post0_ptrs = self.stream.clone_htod(&tails_post0)?;
        let mtp_last_hyper_ptrs = self.stream.clone_htod(&last_hypers)?;
        let commit_stream = self.stream.context().new_stream()?;
        let commit_done = sync_event(&self.stream)?;
        let mtp_qsa_ptrs = QsaBatchPtrs {
            kv: if is_bf16 {
                QsaKvBatchPtrs::Bf16 {
                    k_ptrs: self.stream.clone_htod(&k_or_kq)?,
                    v_ptrs: self.stream.clone_htod(&v_or_ks)?,
                }
            } else {
                QsaKvBatchPtrs::Quant {
                    k_q_ptrs: self.stream.clone_htod(&k_or_kq)?,
                    k_s_ptrs: self.stream.clone_htod(&v_or_ks)?,
                    v_q_ptrs: self.stream.clone_htod(&v_quant_ptrs)?,
                    v_s_ptrs: self.stream.clone_htod(&v_scale_ptrs)?,
                    nvfp4: is_nvfp4,
                }
            },
            idx_tail_ptrs: self.stream.clone_htod(&tails)?,
            k_comp_ptrs: self.stream.clone_htod(&kcomps)?,
        };

        let batch_rt = self.batch.as_mut().expect("reserved above");
        let mut gdn_raw_qkv_hist = Vec::new();
        let mut gdn_rec_k = Vec::new();
        let mut gdn_rec_v = Vec::new();
        let mut gdn_rec_db = Vec::new();
        let mut gdn_commit_table = Vec::new();
        let mut qsa_idx_k_hist = Vec::new();
        let mut qsa_commit_table = Vec::new();
        let mut has_ple = false;

        for (l, lp) in batch_rt.layer_ptrs.iter().enumerate() {
            if self.weights.layers[l].ple.is_some() {
                has_ple = true;
            }
            match lp {
                LayerBatchPtrs::Linear {
                    conv_ptrs,
                    rec_ptrs,
                } => {
                    let raw_hist = self
                        .stream
                        .alloc_zeros::<bf16>(max_verify_rows * conv_dim)?;
                    let rk = self.stream.alloc_zeros::<f32>(max_verify_rows * nk * 128)?;
                    let rv = self.stream.alloc_zeros::<f32>(max_verify_rows * nv * 128)?;
                    let rdb = self.stream.alloc_zeros::<f32>(max_verify_rows * nv * 2)?;
                    gdn_commit_table.push(rk.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rv.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rdb.device_ptr(&self.stream).0);
                    gdn_commit_table.push(rec_ptrs.device_ptr(&self.stream).0);
                    gdn_commit_table.push(raw_hist.device_ptr(&self.stream).0);
                    gdn_commit_table.push(conv_ptrs.device_ptr(&self.stream).0);
                    gdn_raw_qkv_hist.push(raw_hist);
                    gdn_rec_k.push(rk);
                    gdn_rec_v.push(rv);
                    gdn_rec_db.push(rdb);
                }
                LayerBatchPtrs::Full(qp) => {
                    let khist = self
                        .stream
                        .alloc_zeros::<bf16>(max_verify_rows * cfg.indexer_head_dim)?;
                    qsa_commit_table.push(qp.idx_tail_ptrs.device_ptr(&self.stream).0);
                    qsa_commit_table.push(khist.device_ptr(&self.stream).0);
                    qsa_idx_k_hist.push(khist);
                }
            }
        }
        let gdn_commit_ptrs = self.stream.clone_htod(&gdn_commit_table)?;
        let qsa_commit_ptrs = self.stream.clone_htod(&qsa_commit_table)?;
        let ple_x_hist = if has_ple {
            Some(self.stream.alloc_zeros::<bf16>(max_verify_rows * hc_h)?)
        } else {
            None
        };

        batch_rt.spec = Some(BatchSpecRuntime {
            max_draft,
            max_verify_rows,
            extra_mtp,
            mtp_qsa_ptrs,
            mtp_last_hyper_ptrs,
            mtp_idx_tail_ptrs,
            mtp_idx_tail_post0_ptrs,
            commit_stream,
            commit_done,
            commit_pending: false,
            commit_slot_ids_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            commit_base_pos_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            commit_token_ids_dev: self.stream.alloc_zeros::<u32>(max_verify_rows)?,
            gdn_raw_qkv_hist,
            gdn_rec_k,
            gdn_rec_v,
            gdn_rec_db,
            gdn_commit_ptrs,
            qsa_idx_k_hist,
            qsa_commit_ptrs,
            ple_x_hist,
            row_slot_ids_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_positions_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_rope_deltas_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            row_src_dev: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            keep_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            row_starts_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            row_counts_dev: self.stream.alloc_zeros::<i32>(MAX_QWEN4_BATCH)?,
            root_tokens_dev: self.stream.alloc_zeros::<u32>(max_batch)?,
            draft_tokens_dev: self
                .stream
                .alloc_zeros::<u32>(MAX_QWEN4_DRAFT * max_batch)?,
            draft_tokens_host: PinnedBuf::zeros(&self.stream, MAX_QWEN4_DRAFT * max_batch)?,
            verify_preds_dev: self.stream.alloc_zeros::<u32>(max_verify_rows)?,
            verify_preds_host: PinnedBuf::zeros(&self.stream, max_verify_rows)?,
            verify_sample_out: self.stream.alloc_zeros::<i32>(max_verify_rows)?,
            verify_sample_host: PinnedBuf::zeros(&self.stream, max_verify_rows)?,
            verify_logits: None,
            verify_hyper: self.stream.alloc_zeros::<bf16>(max_verify_rows * hc_h)?,
            mtp_hyper_out: self.stream.alloc_zeros::<bf16>(max_batch * hc_h)?,
            mtp_preds_dev: self.stream.alloc_zeros::<u32>(max_batch)?,
            mtp_preds_host: PinnedBuf::zeros(&self.stream, max_batch)?,
            mtp_sample_out: self.stream.alloc_zeros::<i32>(max_batch)?,
            mtp_sample_host: PinnedBuf::zeros(&self.stream, max_batch)?,
            mtp_logits: None,
            verify_graphs: GraphCache::default(),
            mtp_step_graphs: GraphCache::default(),
        });
        Ok(())
    }

    /// Pre-allocates full-vocabulary BF16 logit buffers for non-greedy `step_batch_spec`
    /// (`verify_logits` + `mtp_logits`) before VMM pool lock-down so runtime sampling never
    /// competes for VRAM with the GPU KV pool.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation fails.
    pub fn preallocate_batch_spec_logits(&mut self) -> anyhow::Result<()> {
        let vocab = self.config.vocab_size;
        if let Some(batch_rt) = &mut self.batch {
            let max_batch = batch_rt.max_batch;
            if let Some(spec) = &mut batch_rt.spec {
                let max_vrows = spec.max_verify_rows;
                if spec.verify_logits.is_none() {
                    spec.verify_logits = Some(self.stream.alloc_zeros::<bf16>(max_vrows * vocab)?);
                }
                if spec.mtp_logits.is_none() {
                    spec.mtp_logits = Some(self.stream.alloc_zeros::<bf16>(max_batch * vocab)?);
                }
            }
        }
        Ok(())
    }

    /// Maximum draft tokens per stream reserved for [`Self::step_batch_spec`] (`0` if unreserved).
    #[must_use]
    pub fn max_batch_spec_draft(&self) -> usize {
        self.batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .map_or(0, |s| s.max_draft)
    }

    /// Maximum total verify rows `batch * (k_draft + 1)` reserved for [`Self::step_batch_spec`].
    #[must_use]
    pub fn max_batch_spec_verify_rows(&self) -> usize {
        self.batch
            .as_ref()
            .and_then(|b| b.spec.as_ref())
            .map_or(0, |s| s.max_verify_rows)
    }

    /// Maximum concurrent sequences currently reserved for batched decoding (`1` if unreserved).
    #[must_use]
    pub fn max_batch(&self) -> usize {
        self.batch.as_ref().map_or(1, |b| b.max_batch)
    }

    /// Current token position of batch slot `slot` (`0..self.max_batch()`).
    #[must_use]
    pub fn slot_position(&self, slot: usize) -> usize {
        if slot == 0 {
            self.pos
        } else {
            self.batch
                .as_ref()
                .and_then(|b| b.extra_slots.get(slot - 1))
                .map_or(0, |s| s.pos)
        }
    }

    fn reset_active_slot_layers(&mut self) -> anyhow::Result<()> {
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
        self.pos = 0;
        self.rope_delta = 0;
        self.live_kv_key.clear();
        self.live_kv_rope_delta = 0;
        self.live_kv_mtp_pos = 0;
        Ok(())
    }

    /// Resets KV/GDN/PLE state of `slot` to position 0 without affecting other slots.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()` or any CUDA memset fails.
    pub fn reset_slot(&mut self, slot: usize) -> anyhow::Result<()> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            return self.reset();
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<()> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            let r = self.reset_active_slot_layers();
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            if let Some(spec) = batch_rt.spec.as_mut()
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                self.stream.memset_zeros(&mut emtp.state.idx_tail)?;
                self.stream.memset_zeros(&mut emtp.idx_tail_post0)?;
                emtp.pos = 0;
                emtp.prompt_lookup.reset();
            }
            r
        })();
        self.batch = Some(batch_rt);
        res
    }

    /// Collects `(device_ptr, byte_len, kind)` entries for every state buffer in the active slot in
    /// a deterministic order for zero-sync contiguous-slab prefix capture and live-slot KV-skip restore.
    fn collect_active_prefix_regions(
        &self,
        pos: usize,
        mtp_pos: Option<usize>,
        include_dflash2: bool,
    ) -> (Vec<(u64, usize, PrefixRegionKind)>, usize) {
        let mut out = Vec::with_capacity(self.layers.len() * 4 + 32);
        for layer in &self.layers {
            match layer {
                LayerState::Linear(g) => {
                    out.push((
                        g.conv.device_ptr(&self.stream).0,
                        g.conv.len() * std::mem::size_of::<bf16>(),
                        PrefixRegionKind::Mutable,
                    ));
                    out.push((
                        g.recurrent.device_ptr(&self.stream),
                        g.recurrent.byte_len(),
                        PrefixRegionKind::Mutable,
                    ));
                }
                LayerState::Full(q) => {
                    q.append_regions(
                        &self.stream,
                        pos,
                        &self.config,
                        PrefixRegionKind::FullKv,
                        &mut out,
                    );
                }
            }
        }
        for p in self.ple_states.iter().flatten() {
            out.push((
                p.conv.device_ptr(&self.stream).0,
                p.conv.len() * std::mem::size_of::<bf16>(),
                PrefixRegionKind::Mutable,
            ));
        }
        if let (Some(m), Some(mp)) = (&self.mtp, mtp_pos) {
            m.state.append_regions(
                &self.stream,
                mp,
                &self.config,
                PrefixRegionKind::MtpKv,
                &mut out,
            );
            out.push((
                m.last_target_hyper.device_ptr(&self.stream).0,
                m.last_target_hyper.len() * std::mem::size_of::<bf16>(),
                PrefixRegionKind::Mutable,
            ));
        }
        let pre_df = out.len();
        if include_dflash2 && let Some(dflash2) = &self.dflash2 {
            let mut df_tmp = Vec::with_capacity(16);
            dflash2.append_regions(&self.stream, &mut df_tmp);
            for (ptr, bytes) in df_tmp {
                out.push((ptr, bytes, PrefixRegionKind::Mutable));
            }
        }
        let dflash2_regions = out.len() - pre_df;
        (out, dflash2_regions)
    }

    /// Snapshots the currently active slot (slot 0, or a swapped-in extra slot) at `self.pos`
    /// into a single contiguous GPU VRAM slab (`~1.5 TB/s` async `DtoD`) when VRAM allows, or a
    /// page-locked UVA host slab (`HostMapped` async DMA) when VRAM is tight.
    fn capture_active_prefix_snapshot(
        &mut self,
        key: &[u32],
        raw_tokens: &[u32],
    ) -> anyhow::Result<Qwen4PrefixSnapshot> {
        const ALIGN: usize = 256;
        const GPU_PREFIX_RESERVE: usize = 512 << 20;

        let pos = self.pos;
        ensure!(
            pos > 0 && key.len() == pos && raw_tokens.len() == pos,
            "prefix snapshot length mismatch (pos={pos}, key={}, raw={})",
            key.len(),
            raw_tokens.len()
        );
        let mtp_pos = self.mtp.as_ref().map(|m| m.pos);
        let (src_regions, dflash2_regions) =
            self.collect_active_prefix_regions(pos, mtp_pos, self.dflash2.is_some());
        let mut regions = Vec::with_capacity(src_regions.len());
        let mut total_bytes = 0usize;
        for &(_, bytes, _) in &src_regions {
            let aligned = total_bytes.next_multiple_of(ALIGN);
            regions.push(SlabRegion {
                offset: aligned,
                bytes,
            });
            total_bytes = aligned + bytes;
        }
        let slab_bytes = total_bytes.max(ALIGN);

        // Prefer GPU VRAM when headroom allows (evicting older GPU slabs first so a new long
        // context reuses their VRAM without spilling to PCIe); fall back to page-locked host RAM.
        let mut use_device = self
            .stream
            .context()
            .mem_get_info()
            .is_ok_and(|(free, _)| free >= slab_bytes.saturating_add(GPU_PREFIX_RESERVE));
        if !use_device
            && let Some(c) = &mut self.prefix_cache
            && c.evict_device_entries() > 0
        {
            self.stream.synchronize()?;
            use_device = self
                .stream
                .context()
                .mem_get_info()
                .is_ok_and(|(free, _)| free >= slab_bytes.saturating_add(GPU_PREFIX_RESERVE));
        }

        let slab = if use_device {
            // SAFETY: every region in `slab` is overwritten by `copy_uva_bytes_async` below before
            // any restore reads it.
            match unsafe { self.stream.alloc::<u8>(slab_bytes) } {
                Ok(dev) => PrefixSlab::Device(dev),
                Err(_) => {
                    // SAFETY: overwritten by `copy_uva_bytes_async` below before any read.
                    PrefixSlab::PinnedHost(unsafe {
                        HostMapped::alloc_uninit(&self.stream, slab_bytes)?
                    })
                }
            }
        } else {
            // SAFETY: overwritten by `copy_uva_bytes_async` below before any read.
            PrefixSlab::PinnedHost(unsafe { HostMapped::alloc_uninit(&self.stream, slab_bytes)? })
        };

        self.stream.context().bind_to_thread()?;
        let slab_base = slab.device_ptr(&self.stream);
        for (&(src_ptr, bytes, _), reg) in src_regions.iter().zip(&regions) {
            // SAFETY: `src_ptr` and `slab_base + reg.offset` are valid, disjoint UVA spans for
            // `bytes` live on `self.stream`.
            unsafe {
                copy_uva_bytes_async(
                    &self.stream,
                    src_ptr,
                    slab_base + u64::try_from(reg.offset)?,
                    bytes,
                )?;
            }
        }

        Ok(Qwen4PrefixSnapshot::new(
            key.to_vec(),
            raw_tokens.to_vec(),
            pos,
            self.rope_delta,
            self.ple_hist_host,
            mtp_pos,
            dflash2_regions,
            regions,
            slab,
            slab_bytes,
        ))
    }

    /// Restores a contiguous-slab prefix snapshot into the currently active slot via async UVA
    /// copies (`~1.5 TB/s` DtoD for GPU slabs, full PCIe DMA for pinned host slabs) and maps VMM
    /// pages up to `target_positions`.
    fn restore_active_prefix_snapshot(
        &mut self,
        snap: &Qwen4PrefixSnapshot,
        target_positions: usize,
    ) -> anyhow::Result<()> {
        self.ensure_active_mapped(target_positions)?;
        if let (Some(m), Some(mp)) = (&mut self.mtp, snap.mtp_pos) {
            m.state
                .ensure_mapped(mp.max(1), &self.config, &self.stream)?;
        }
        let include_dflash2 = self.dflash2.is_some() && snap.dflash2_regions > 0;
        let (dst_regions, df_count) =
            self.collect_active_prefix_regions(snap.pos, snap.mtp_pos, include_dflash2);
        let snap_slice = if include_dflash2 {
            ensure!(
                df_count == snap.dflash2_regions && dst_regions.len() == snap.regions.len(),
                "prefix snapshot region count mismatch ({} != {})",
                dst_regions.len(),
                snap.regions.len()
            );
            &snap.regions[..]
        } else {
            let base_len = snap.regions.len().saturating_sub(snap.dflash2_regions);
            ensure!(
                dst_regions.len() == base_len,
                "prefix snapshot base region count mismatch ({} != {base_len})",
                dst_regions.len()
            );
            &snap.regions[..base_len]
        };
        self.stream.context().bind_to_thread()?;
        let kv_live = self.live_kv_key.len() >= snap.pos
            && self.live_kv_rope_delta == snap.rope_delta
            && self.live_kv_key[..snap.pos] == snap.key[..snap.pos];
        let mtp_kv_live = kv_live && snap.mtp_pos.is_some_and(|mp| self.live_kv_mtp_pos >= mp);
        let slab_base = snap.slab.device_ptr(&self.stream);
        for (&(dst_ptr, dst_bytes, kind), reg) in dst_regions.iter().zip(snap_slice) {
            ensure!(
                dst_bytes == reg.bytes,
                "prefix snapshot region byte length mismatch ({dst_bytes} != {})",
                reg.bytes
            );
            if (kind == PrefixRegionKind::FullKv && kv_live)
                || (kind == PrefixRegionKind::MtpKv && mtp_kv_live)
            {
                continue;
            }
            // SAFETY: `slab_base + reg.offset` and `dst_ptr` are valid, disjoint UVA spans for
            // `reg.bytes` live on `self.stream`.
            unsafe {
                copy_uva_bytes_async(
                    &self.stream,
                    slab_base + u64::try_from(reg.offset)?,
                    dst_ptr,
                    reg.bytes,
                )?;
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            self.stream
                .memcpy_htod(&snap.ple_hist_host, &mut ple.token_hist)?;
        }
        self.ple_hist_host = snap.ple_hist_host;
        self.pos = snap.pos;
        self.rope_delta = snap.rope_delta;
        let pos_i32 = i32::try_from(self.pos)?;
        self.stream
            .memcpy_htod(&[pos_i32, self.rope_delta], &mut self.scratch.pos_dev)?;
        if let Some(m) = &mut self.mtp {
            if let Some(mp) = snap.mtp_pos {
                m.pos = mp;
                m.pending_t1 = None;
                m.prompt_lookup.restore_prefix(&snap.raw_tokens);
                let mtp_pos_i32 = i32::try_from(m.pos)?;
                self.stream
                    .memcpy_htod(&[mtp_pos_i32, self.rope_delta], &mut m.pos_dev)?;
                self.stream
                    .memcpy_htod(&[pos_i32, self.rope_delta], &mut m.sample_pos_dev)?;
            } else {
                m.reset(&self.stream)?;
            }
        }
        if include_dflash2 && let Some(dflash2) = &mut self.dflash2 {
            dflash2.restore_compact_head(&self.stream, &self.weights.lm_head, &snap.raw_tokens)?;
        }
        Ok(())
    }

    /// Prefills the active slot (`slot 0` or a swapped-in extra slot) using `self.prefix_cache`
    /// when available, restoring the longest matching prefix and capturing new snapshots at
    /// `save_points` with zero extra token compute.
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates prefix cache restore, media rebasing, segmented prefill, and snapshot saves"
    )]
    fn prefill_active_cached(
        &mut self,
        tokens: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Sampling,
        reset_mtp: bool,
    ) -> anyhow::Result<BatchPrefillResult> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        if self.prefix_cache.is_none() || key.len() != tokens.len() {
            self.reset_active_slot_layers()?;
            if reset_mtp && let Some(mtp) = self.mtp.as_mut() {
                mtp.reset(&self.stream)?;
            }
            if let Some(dflash2) = self.dflash2.as_mut() {
                dflash2.reset(&self.stream, &self.weights.lm_head)?;
            }
            let (first_token, vision_seconds, vision_cached) =
                self.prefill_sampled_multimodal(tokens, media, sampling)?;
            self.slot0_active = true;
            return Ok(BatchPrefillResult {
                first_token,
                cached_tokens: 0,
                vision_seconds,
                vision_cached,
            });
        }

        let straddles_media = |cut: usize| {
            media
                .iter()
                .any(|m| m.offset < cut && cut < m.offset + m.image.tokens())
        };

        // 1. Look up longest cached prefix strictly shorter than `tokens.len()`.
        let mut cached_len = 0usize;
        let mut cache = self.prefix_cache.take();
        if let Some(c) = cache.as_mut() {
            let mut max_len = tokens.len().saturating_sub(1);
            while max_len > 0 {
                let Some(idx) = c.find_longest(key, max_len) else {
                    break;
                };
                let candidate_len = c.get(idx).pos;
                if straddles_media(candidate_len) {
                    max_len = candidate_len.saturating_sub(1);
                    continue;
                }
                // Check MTP / DFlash 2 presence compatibility.
                if (self.mtp.is_some() && c.get(idx).mtp_pos.is_none())
                    || (self.dflash2.is_some() && c.get(idx).dflash2_regions == 0)
                {
                    max_len = candidate_len.saturating_sub(1);
                    continue;
                }
                let snap = c.get(idx);
                self.restore_active_prefix_snapshot(snap, tokens.len())?;
                cached_len = candidate_len;
                break;
            }
        }
        self.prefix_cache = cache;

        if cached_len == 0 {
            self.reset_active_slot_layers()?;
            if reset_mtp && let Some(mtp) = self.mtp.as_mut() {
                mtp.reset(&self.stream)?;
            }
            if let Some(dflash2) = self.dflash2.as_mut() {
                dflash2.reset(&self.stream, &self.weights.lm_head)?;
            }
        }

        // Media entirely inside `0..cached_len` need neither vision encoding nor prefill.
        let mut vision_cached = media
            .iter()
            .filter(|m| m.offset + m.image.tokens() <= cached_len)
            .count();

        // 2. Collect sorted, valid save points strictly inside `cached_len..tokens.len()`.
        // Skip redundant re-captures when a warm prefix hit is already within 128 tokens of a
        // save point (re-prefilling <128 delta tokens costs <1 ms, whereas allocating and copying
        // a multi-GiB snapshot on every short turn adds 15–30 ms to warm TTFT).
        let min_save = if cached_len > 0 {
            cached_len.saturating_add(128)
        } else {
            1
        };
        let mut stops: Vec<usize> = save_points
            .iter()
            .copied()
            .filter(|&p| p >= min_save && p < tokens.len() && !straddles_media(p))
            .collect();
        stops.sort_unstable();
        stops.dedup();
        stops.push(tokens.len());

        let mut cur = cached_len;
        let mut vision_seconds = 0.0f64;
        let mut first_token = 0u32;
        for (si, &end) in stops.iter().enumerate() {
            let is_final = si + 1 == stops.len();
            let seg_tokens = &tokens[cur..end];
            let seg_media: Vec<BatchMedia<'_>> = media
                .iter()
                .filter(|m| m.offset >= cur && m.offset + m.image.tokens() <= end)
                .map(|m| BatchMedia {
                    offset: m.offset - cur,
                    image: m.image,
                })
                .collect();
            let seg_sampling = if is_final { sampling } else { Sampling::GREEDY };
            let (tok, vis_s, vis_c) =
                self.prefill_sampled_multimodal(seg_tokens, &seg_media, seg_sampling)?;
            vision_seconds += vis_s;
            vision_cached += vis_c;
            first_token = tok;
            cur = end;

            if !is_final
                && let Ok(snap) = self.capture_active_prefix_snapshot(&key[..end], &tokens[..end])
                && let Some(c) = &mut self.prefix_cache
            {
                c.insert(snap);
            }
        }

        self.live_kv_key.clear();
        self.live_kv_key.extend_from_slice(key);
        self.live_kv_rope_delta = self.rope_delta;
        self.live_kv_mtp_pos = self.mtp.as_ref().map_or(0, |m| m.pos);
        self.slot0_active = true;

        Ok(BatchPrefillResult {
            first_token,
            cached_tokens: cached_len,
            vision_seconds,
            vision_cached,
        })
    }

    /// Prefills `slot` with prefix-cache lookup and snapshot capture at `save_points`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity,
    /// `media` is non-empty without an attached vision tower, or any CUDA kernel fails.
    pub fn prefill_slot_cached(
        &mut self,
        slot: usize,
        tokens: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Sampling,
    ) -> anyhow::Result<BatchPrefillResult> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            // DMTP layer 4 uses full BF16 attention; beyond 16K tokens bundled/external MTP is
            // faster while keeping DMTP (~4.7 tok/rd) on <=16K prompts.
            let skip_long_dmtp = self
                .dflash2
                .as_ref()
                .is_some_and(|d| d.weights.has_full_attention())
                && self.has_mtp()
                && tokens.len() > 16_384;
            let saved_dflash2 = if skip_long_dmtp {
                self.dflash2.take()
            } else {
                None
            };
            let res = self.prefill_active_cached(tokens, key, media, save_points, sampling, true);
            if let Some(df) = saved_dflash2 {
                self.dflash2 = Some(df);
            }
            self.dflash2_slot0_valid = self.dflash2.is_some() && !skip_long_dmtp;
            return res;
        }
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        // Reclaim any lazily retained idle slots before taking `self.batch` out for swap.
        if let Some(batch_rt) = &self.batch
            && let Some(extra) = batch_rt.extra_slots.get(slot - 1)
        {
            let em = batch_rt
                .spec
                .as_ref()
                .and_then(|sp| sp.extra_mtp.get(slot - 1))
                .map(|m| &m.state);
            let (ng, nh) = Self::layers_needed_pages(&extra.layers, em, tokens.len(), &self.config);
            if ng > 0 || nh > 0 {
                self.reclaim_idle_slots_if_needed(ng, nh, Some(slot))?;
            }
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let swap_mtp = batch_rt.spec.is_some() && self.mtp.is_some();
        let saved_mtp = if swap_mtp { None } else { self.mtp.take() };
        let saved_dflash2 = self.dflash2.take();
        let res = (|| -> anyhow::Result<BatchPrefillResult> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            let mut saved_pending_t1 = None;
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                saved_pending_t1 = mtp.pending_t1.take();
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
            }
            let r = self.prefill_active_cached(tokens, key, media, save_points, sampling, swap_mtp);
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
                mtp.pending_t1 = saved_pending_t1;
            }
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            r
        })();
        self.dflash2 = saved_dflash2;
        if let Some(m) = saved_mtp {
            self.mtp = Some(m);
        }
        self.batch = Some(batch_rt);
        res
    }

    /// Resets `slot`, prefills `tokens` using the full prefill pipeline, and returns the first
    /// generated token drawn with `sampling`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity, or
    /// any CUDA kernel fails.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        sampling: Sampling,
    ) -> anyhow::Result<u32> {
        let (tok, _, _) = self.prefill_slot_multimodal(slot, tokens, &[], sampling)?;
        Ok(tok)
    }

    /// Resets `slot`, prefills a multimodal prompt (`tokens` + `media`), and returns
    /// `(first_token, vision_encode_seconds, vision_cache_hits)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `slot >= self.max_batch()`, `tokens` is empty or exceeds capacity,
    /// `media` is non-empty without an attached vision tower, or any CUDA kernel fails.
    pub fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Sampling,
    ) -> anyhow::Result<(u32, f64, usize)> {
        self.wait_batch_spec_commit()?;
        if slot == 0 {
            self.reset()?;
            let res = self.prefill_sampled_multimodal(tokens, media, sampling)?;
            self.slot0_active = true;
            return Ok(res);
        }
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            tokens.len() <= self.capacity,
            "prompt length {} exceeds capacity {}",
            tokens.len(),
            self.capacity
        );
        if let Some(batch_rt) = &self.batch
            && let Some(extra) = batch_rt.extra_slots.get(slot - 1)
        {
            let em = batch_rt
                .spec
                .as_ref()
                .and_then(|sp| sp.extra_mtp.get(slot - 1))
                .map(|m| &m.state);
            let (ng, nh) = Self::layers_needed_pages(&extra.layers, em, tokens.len(), &self.config);
            if ng > 0 || nh > 0 {
                self.reclaim_idle_slots_if_needed(ng, nh, Some(slot))?;
            }
        }
        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let swap_mtp = batch_rt.spec.is_some() && self.mtp.is_some();
        let saved_mtp = if swap_mtp { None } else { self.mtp.take() };
        let saved_dflash2 = self.dflash2.take();
        let res = (|| -> anyhow::Result<(u32, f64, usize)> {
            let extra = batch_rt
                .extra_slots
                .get_mut(slot - 1)
                .with_context(|| format!("slot {slot} out of range"))?;
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            let mut saved_pending_t1 = None;
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                saved_pending_t1 = mtp.pending_t1.take();
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
            }
            let r = (|| -> anyhow::Result<(u32, f64, usize)> {
                self.reset_active_slot_layers()?;
                if swap_mtp && let Some(mtp) = self.mtp.as_mut() {
                    mtp.reset(&self.stream)?;
                }
                let out = self.prefill_sampled_multimodal(tokens, media, sampling)?;
                self.slot0_active = true;
                Ok(out)
            })();
            if swap_mtp
                && let (Some(mtp), Some(spec)) = (self.mtp.as_mut(), batch_rt.spec.as_mut())
                && let Some(emtp) = spec.extra_mtp.get_mut(slot - 1)
            {
                std::mem::swap(&mut mtp.state, &mut emtp.state);
                std::mem::swap(&mut mtp.idx_tail_post0, &mut emtp.idx_tail_post0);
                std::mem::swap(&mut mtp.last_target_hyper, &mut emtp.last_target_hyper);
                std::mem::swap(&mut mtp.pos, &mut emtp.pos);
                std::mem::swap(&mut mtp.prompt_lookup, &mut emtp.prompt_lookup);
                mtp.pending_t1 = saved_pending_t1;
            }
            std::mem::swap(&mut self.layers, &mut extra.layers);
            std::mem::swap(&mut self.ple_states, &mut extra.ple_states);
            std::mem::swap(&mut self.ple_hist_host, &mut extra.ple_hist_host);
            std::mem::swap(&mut self.pos, &mut extra.pos);
            std::mem::swap(&mut self.rope_delta, &mut extra.rope_delta);
            std::mem::swap(&mut self.slot0_active, &mut extra.slot_active);
            std::mem::swap(&mut self.live_kv_key, &mut extra.live_kv_key);
            std::mem::swap(&mut self.live_kv_rope_delta, &mut extra.live_kv_rope_delta);
            std::mem::swap(&mut self.live_kv_mtp_pos, &mut extra.live_kv_mtp_pos);
            r
        })();
        if !swap_mtp {
            self.mtp = saved_mtp;
        }
        self.dflash2 = saved_dflash2;
        self.batch = Some(batch_rt);
        res
    }

    /// Runs one batched decode step across `slots` (`1..=max_batch` distinct active slots), using
    /// a captured per-batch-size CUDA graph, and returns the next token ID for each slot.
    ///
    /// Guarantees 100% bit-exact parity with single-stream [`Self::step`] / [`Self::step_sampled`].
    ///
    /// # Errors
    ///
    /// Returns an error if `slots`, `tokens`, and `samplings` lengths differ, any slot is
    /// duplicated or out of range, capacity is exceeded, or any CUDA operation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "validates slots, uploads compact metadata, replays captured graph, and samples all batch rows"
    )]
    pub fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        self.wait_batch_spec_commit()?;
        let batch = slots.len();
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&batch),
            "step_batch requires 1..={MAX_QWEN4_BATCH} slots, got {batch}"
        );
        ensure!(
            tokens.len() == batch && samplings.len() == batch,
            "step_batch length mismatch: slots={batch}, tokens={}, samplings={}",
            tokens.len(),
            samplings.len()
        );
        if batch == 1 && slots[0] == 0 {
            return Ok(vec![self.step_sampled(tokens[0], samplings[0])?]);
        }

        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<Vec<u32>> {
            ensure!(
                batch <= batch_rt.max_batch,
                "step_batch batch={batch} exceeds reserved max_batch={}",
                batch_rt.max_batch
            );
            let mut seen = [false; MAX_QWEN4_BATCH];
            let mut slot_ids_h = [0i32; MAX_QWEN4_BATCH];
            let mut positions_h = [0i32; MAX_QWEN4_BATCH];
            let mut rope_deltas_h = [0i32; MAX_QWEN4_BATCH];
            let mut any_sparse = false;
            for (i, &s) in slots.iter().enumerate() {
                ensure!(
                    s < batch_rt.max_batch,
                    "slot {s} out of range (max_batch={})",
                    batch_rt.max_batch
                );
                ensure!(!seen[s], "duplicate slot {s} in step_batch");
                seen[s] = true;
                let (pos, rdelta) = if s == 0 {
                    (self.pos, self.rope_delta)
                } else {
                    (
                        batch_rt.extra_slots[s - 1].pos,
                        batch_rt.extra_slots[s - 1].rope_delta,
                    )
                };
                ensure!(
                    pos < self.capacity,
                    "slot {s} position {pos} reached capacity {}",
                    self.capacity
                );
                if (pos + 1) > self.config.indexer_budget {
                    any_sparse = true;
                }
                slot_ids_h[i] = i32::try_from(s)?;
                positions_h[i] = i32::try_from(pos)?;
                rope_deltas_h[i] = rdelta;
            }

            Self::ensure_batch_slots_mapped(
                self.kv_pools.as_ref(),
                &self.config,
                &self.stream,
                self.capacity,
                &mut self.layers,
                self.pos,
                self.slot0_active,
                &mut self.live_kv_key,
                &mut self.live_kv_mtp_pos,
                None,
                &mut batch_rt.extra_slots,
                None,
                slots,
                1,
            )?;

            let all_greedy = samplings.iter().all(Sampling::is_greedy);
            let need_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (batch > 32 && !self.weights.lm_head.is_nvfp4());
            if need_logits
                && batch_rt
                    .batch_logits
                    .as_ref()
                    .is_none_or(|b| b.len() < batch * self.config.vocab_size)
            {
                batch_rt.batch_logits = Some(
                    self.stream
                        .alloc_zeros::<bf16>(batch_rt.max_batch * self.config.vocab_size)?,
                );
            }

            if self.has_mmap_ple() {
                let slot_hists: Vec<[i64; 2]> = slots
                    .iter()
                    .map(|&s| {
                        if s == 0 {
                            self.ple_hist_host
                        } else {
                            batch_rt.extra_slots[s - 1].ple_hist_host
                        }
                    })
                    .collect();
                self.stage_ple_batch(tokens, &slot_hists)?;
            }
            let mut tok_view = self.scratch.token_ids.slice_mut(..batch);
            self.stream.memcpy_htod(tokens, &mut tok_view)?;
            let mut slot_view = batch_rt.slot_ids_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&slot_ids_h[..batch], &mut slot_view)?;
            let mut pos_view = batch_rt.positions_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&positions_h[..batch], &mut pos_view)?;
            let mut rd_view = batch_rt.rope_deltas_dev.slice_mut(..batch);
            self.stream
                .memcpy_htod(&rope_deltas_h[..batch], &mut rd_view)?;

            let gkey = (batch, any_sparse, all_greedy);
            if !batch_rt.graphs.contains_key(&gkey) {
                let label = format!("qwen4_batch_b{batch}_{any_sparse}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_batch_with(&mut batch_rt, batch, None, any_sparse, all_greedy)
                })
                .with_context(|| format!("capturing {label}"))?;
                if batch_rt.graphs.len() >= MAX_BATCH_GRAPHS {
                    batch_rt.graphs.clear();
                }
                batch_rt.graphs.insert(gkey, graph);
            }
            batch_rt.graphs.launch(&gkey)?;

            // Advance host-side positions and PLE token history trackers.
            for (i, &s) in slots.iter().enumerate() {
                if s == 0 {
                    if let Some(mtp) = &mut self.mtp {
                        mtp.prompt_lookup.observe_one(tokens[i]);
                    }
                    self.pos += 1;
                    self.ple_hist_host = [self.ple_hist_host[1], i64::from(tokens[i])];
                } else {
                    let ex = &mut batch_rt.extra_slots[s - 1];
                    ex.pos += 1;
                    ex.ple_hist_host = [ex.ple_hist_host[1], i64::from(tokens[i])];
                }
            }

            if all_greedy {
                let mut out = vec![0u32; batch];
                self.stream
                    .memcpy_dtoh(&batch_rt.next_tokens_dev.slice(..batch), &mut out)?;
                self.stream.synchronize()?;
                Ok(out)
            } else {
                let pairs: Vec<(Sampling, usize)> = (0..batch)
                    .map(|i| (samplings[i], usize::try_from(positions_h[i]).unwrap_or(0)))
                    .collect();
                self.sample_bufs.upload(&self.stream, &pairs)?;
                let logits = batch_rt
                    .batch_logits
                    .as_ref()
                    .expect("batch_logits allocated above");
                self.sample.run_bf16(
                    &self.stream,
                    &logits.slice(..batch * self.config.vocab_size),
                    self.config.vocab_size,
                    self.config.vocab_size,
                    0.0,
                    &mut self.sample_bufs,
                    &mut batch_rt.batch_sample_out.slice_mut(..batch),
                )?;
                let mut raw = vec![0i32; batch];
                self.stream
                    .memcpy_dtoh(&batch_rt.batch_sample_out.slice(..batch), &mut raw)?;
                self.stream.synchronize()?;
                raw.into_iter().map(|v| Ok(u32::try_from(v)?)).collect()
            }
        })();
        self.batch = Some(batch_rt);
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass batched layer sequence keeps CUDA graph capture order explicit"
    )]
    fn forward_batch_with(
        &mut self,
        batch_rt: &mut BatchRuntime,
        batch: usize,
        verify_w: Option<usize>,
        run_select: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let rows = batch * verify_w.unwrap_or(1);
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let conv_dim = cfg.linear_conv_dim();
        let v_dim = cfg.linear_value_dim();
        let nv = cfg.linear_num_value_heads;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let eos_i64 = i64::from(cfg.primary_eos_id());

        self.ops.embed_repeat(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        let mut hyper_normed_ready = false;
        let mut hyper_prequant_ready = false;
        let mut hyper_inj_ready = false;
        let mut hyper_inv_rms_ready = false;
        let fuse_hc_batch = rows > 64 && h == 2048 && cfg.hc_count == 4;
        let mut prefetch_active = false;
        let prefetch_rate: f32 = 0.85;
        let attn_prefetch_rate = prefetch_rate;
        let enable_prefetch = !cfg!(sm89) && rows <= 2 && verify_w.is_none();
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lw = &self.weights.layers[l];

            // Optional PLE layer (layer 1).
            if let (Some(ple_w), Some(hist_ptrs), Some(conv_ptrs)) = (
                &lw.ple,
                batch_rt.ple_hist_ptrs[l].as_ref(),
                batch_rt.ple_conv_ptrs[l].as_ref(),
            ) {
                match (&ple_w.ngram_table, verify_w) {
                    (PleNgramTable::Fp8 { data, weight_scale }, Some(w)) => {
                        self.ops.ple_gather_fp8_batch_verify(
                            &self.stream,
                            data.slice(),
                            *weight_scale,
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            batch,
                            w,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Bf16 { data }, Some(w)) => {
                        self.ops.ple_gather_bf16_batch_verify(
                            &self.stream,
                            data.slice(),
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            batch,
                            w,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Fp8 { data, weight_scale }, None) => {
                        self.ops.ple_gather_fp8_batch(
                            &self.stream,
                            data.slice(),
                            *weight_scale,
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::Bf16 { data }, None) => {
                        self.ops.ple_gather_bf16_batch(
                            &self.stream,
                            data.slice(),
                            &self.scratch.token_ids.slice(..rows),
                            hist_ptrs,
                            &batch_rt.slot_ids_dev,
                            &ple_w.layer_multipliers,
                            &ple_w.head_vocab_sizes,
                            &ple_w.head_offsets,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows,
                            cfg.heads_per_ngram,
                            cfg.ple_head_dim(),
                            eos_i64,
                        )?;
                    }
                    (PleNgramTable::MmapFp8 { weight_scale, .. }, _) => {
                        let Some(PleStage::Fp8(buf)) = &self.ple_stage else {
                            bail!("missing FP8 PLE staging buffer for mmap PLE table");
                        };
                        self.ops.ple_dequant_staged_fp8(
                            &self.stream,
                            buf.slice(),
                            *weight_scale,
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows * cfg.ple_dim(),
                        )?;
                    }
                    (
                        PleNgramTable::MmapBf16 { .. }
                        | PleNgramTable::MmapHint4XL { .. }
                        | PleNgramTable::MmapNvfp4 { .. },
                        _,
                    ) => {
                        let Some(PleStage::Bf16(buf)) = &self.ple_stage else {
                            bail!("missing BF16 PLE staging buffer for mmap PLE table");
                        };
                        self.ops.ple_copy_staged_bf16(
                            &self.stream,
                            buf.slice(),
                            &mut self.scratch.ple_embed.slice_mut(..rows * cfg.ple_dim()),
                            rows * cfg.ple_dim(),
                        )?;
                    }
                }
                {
                    let ple_in = self.scratch.ple_embed.slice(..rows * cfg.ple_dim());
                    let mut key_out = self.scratch.qkv.slice_mut(..rows * hc_h);
                    let mut val_out = self.scratch.ple_val.slice_mut(..rows * h);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&ple_w.key_proj, &ple_in, &mut key_out),
                            DenseProj::new(&ple_w.value_proj, &ple_in, &mut val_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * hc_h),
                    &ple_w.norm_key,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.hyper.slice(..rows * hc_h),
                    &ple_w.norm_query,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                self.ops.ple_gate(
                    &self.stream,
                    &self.scratch.hc_up.slice(..rows * hc_h),
                    &self.scratch.hyper_normed.slice(..rows * hc_h),
                    &self.scratch.ple_val.slice(..rows * h),
                    &mut self.scratch.conv_qkv.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                self.ops.rms_norm_1p(
                    &self.stream,
                    &self.scratch.conv_qkv.slice(..rows * hc_h),
                    &ple_w.norm_conv,
                    &mut self.scratch.hc_up.slice_mut(..rows * hc_h),
                    rows * cfg.hc_count,
                    h,
                    eps,
                )?;
                if let Some(w) = verify_w {
                    let ple_x_hist = batch_rt
                        .spec
                        .as_mut()
                        .and_then(|s| s.ple_x_hist.as_mut())
                        .context("ple_x_hist missing in batch spec runtime")?;
                    self.ops.ple_dilated_conv_add_batch_verify(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.conv_qkv.slice(..rows * hc_h),
                        &self.scratch.hc_up.slice(..rows * hc_h),
                        &ple_w.conv1d,
                        conv_ptrs,
                        &batch_rt.slot_ids_dev,
                        ple_x_hist,
                        batch,
                        w,
                        hc_h,
                    )?;
                } else {
                    self.ops.ple_dilated_conv_add_batch(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.conv_qkv.slice(..rows * hc_h),
                        &self.scratch.hc_up.slice(..rows * hc_h),
                        &ple_w.conv1d,
                        conv_ptrs,
                        &batch_rt.slot_ids_dev,
                        rows,
                        hc_h,
                    )?;
                }
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }

            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.attn_hc,
                &mut self.scratch,
                rows,
                hyper_normed_ready,
                hyper_prequant_ready,
                hyper_inj_ready,
                hyper_inv_rms_ready,
            )?;

            match (&lw.attn, &batch_rt.layer_ptrs[l]) {
                (
                    Qwen4AttnWeights::Linear(gdn),
                    LayerBatchPtrs::Linear {
                        conv_ptrs,
                        rec_ptrs,
                    },
                ) => {
                    let gdn_ab_forked = {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qkv_out = self.scratch.qkv.slice_mut(..rows * conv_dim);
                        let mut z_out = self.scratch.z_or_q.slice_mut(..rows * v_dim);
                        let mut b_out = self.scratch.b_in.slice_mut(..rows * nv);
                        let mut a_out = self.scratch.a_in.slice_mut(..rows * nv);
                        let mut gdn_ab_forked = false;
                        if let (Some(qkv_bf), Some(z_bf)) =
                            (gdn.in_proj_qkv.as_bf16(), gdn.in_proj_z.as_bf16())
                        {
                            self.linear.gemm_bf16(
                                &self.stream,
                                &mut [
                                    Bf16Proj::new(qkv_bf, &x, &mut qkv_out),
                                    Bf16Proj::new(z_bf, &x, &mut z_out),
                                    Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                    Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                ],
                                rows,
                            )?;
                        } else {
                            // Keep an unbroken PDL chain `hc_up_mix -> linear_fp8_k2048 (qkv+z)`
                            // on `self.stream`, then fork tiny 8-CTA `a/b` (`256 KB`) onto
                            // `aux_stream` to overlap with `gdn_conv1d_silu_batch` (`mixed` stays
                            // live until the next `run_hc_inner`).
                            self.linear.run(
                                &self.stream,
                                &self.ops,
                                &mut [
                                    DenseProj::new(&gdn.in_proj_qkv, &x, &mut qkv_out),
                                    DenseProj::new(&gdn.in_proj_z, &x, &mut z_out),
                                ],
                                rows,
                                &mut self.fp8_scratch,
                            )?;
                            if h == 2048 && rows <= 128 {
                                self.fork_event.record(&self.stream)?;
                                self.aux_stream.wait(&self.fork_event)?;
                                self.ops.small_bf16_k2048_rows(
                                    &self.aux_stream,
                                    &gdn.in_proj_b,
                                    &gdn.in_proj_a,
                                    &x,
                                    &mut b_out,
                                    &mut a_out,
                                    rows,
                                    nv,
                                    nv,
                                )?;
                                self.join_event.record(&self.aux_stream)?;
                                gdn_ab_forked = true;
                            } else {
                                self.linear.gemm_bf16(
                                    &self.stream,
                                    &mut [
                                        Bf16Proj::new(&gdn.in_proj_b, &x, &mut b_out),
                                        Bf16Proj::new(&gdn.in_proj_a, &x, &mut a_out),
                                    ],
                                    rows,
                                )?;
                            }
                        }
                        gdn_ab_forked
                    };

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &gdn.out_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    if let Some(w) = verify_w {
                        let spec = batch_rt
                            .spec
                            .as_mut()
                            .context("batch spec runtime missing")?;
                        self.ops.gdn_conv1d_silu_batch_verify(
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * conv_dim),
                            &gdn.conv1d,
                            conv_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut spec.gdn_raw_qkv_hist[gdn_idx],
                            &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                            batch,
                            w,
                            conv_dim,
                        )?;
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        self.ops.gdn_recurrence_verify_record_batch(
                            &self.stream,
                            &self.scratch.conv_qkv.slice(..rows * conv_dim),
                            &self.scratch.b_in.slice(..rows * nv),
                            &self.scratch.a_in.slice(..rows * nv),
                            &gdn.a_log,
                            &gdn.dt_bias,
                            rec_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut spec.gdn_rec_k[gdn_idx],
                            &mut spec.gdn_rec_v[gdn_idx],
                            &mut spec.gdn_rec_db[gdn_idx],
                            &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                            batch,
                            w,
                            cfg.linear_num_key_heads,
                            nv,
                            self.gdn_state_mode.kernel_fmt(),
                        )?;
                    } else {
                        self.ops.gdn_conv1d_silu_batch(
                            &self.stream,
                            &self.scratch.qkv.slice(..rows * conv_dim),
                            &gdn.conv1d,
                            conv_ptrs,
                            &batch_rt.slot_ids_dev,
                            &mut self.scratch.conv_qkv.slice_mut(..rows * conv_dim),
                            rows,
                            conv_dim,
                        )?;
                        if gdn_ab_forked {
                            self.stream.wait(&self.join_event)?;
                        }
                        match self.gdn_state_mode {
                            Qwen4GdnStateMode::F32 => self.ops.gdn_recurrence_batch(
                                &self.stream,
                                &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                &self.scratch.b_in.slice(..rows * nv),
                                &self.scratch.a_in.slice(..rows * nv),
                                &gdn.a_log,
                                &gdn.dt_bias,
                                rec_ptrs,
                                &batch_rt.slot_ids_dev,
                                &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                rows,
                                cfg.linear_num_key_heads,
                                nv,
                            )?,
                            Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => {
                                self.ops.gdn_recurrence_batch_u16(
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                    &self.scratch.b_in.slice(..rows * nv),
                                    &self.scratch.a_in.slice(..rows * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    rec_ptrs,
                                    &batch_rt.slot_ids_dev,
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                    rows,
                                    cfg.linear_num_key_heads,
                                    nv,
                                    self.gdn_state_mode == Qwen4GdnStateMode::Bf16,
                                )?;
                            }
                            Qwen4GdnStateMode::Fp8 => {
                                self.ops.gdn_recurrence_batch_fp8(
                                    &self.stream,
                                    &self.scratch.conv_qkv.slice(..rows * conv_dim),
                                    &self.scratch.b_in.slice(..rows * nv),
                                    &self.scratch.a_in.slice(..rows * nv),
                                    &gdn.a_log,
                                    &gdn.dt_bias,
                                    rec_ptrs,
                                    &batch_rt.slot_ids_dev,
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * v_dim),
                                    rows,
                                    cfg.linear_num_key_heads,
                                    nv,
                                )?;
                            }
                        }
                    }
                    gdn_idx += 1;
                    self.ops.rms_norm_gated(
                        &self.stream,
                        &self.scratch.core_or_gate.slice(..rows * v_dim),
                        &self.scratch.z_or_q.slice(..rows * v_dim),
                        &gdn.norm,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * v_dim),
                        rows * nv,
                        eps,
                        cfg.linear_gate_is_sigmoid(),
                    )?;
                    {
                        let x_out = self.scratch.normed_or_attn.slice(..rows * v_dim);
                        let mut out_b = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&gdn.out_proj, &x_out, &mut out_b)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                }
                (Qwen4AttnWeights::Full(qsa), LayerBatchPtrs::Full(qsa_ptrs)) => {
                    {
                        let x = self.scratch.mixed.slice(..rows * h);
                        let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
                        let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
                        let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
                        let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [
                                DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                                DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                                DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                                DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                            ],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }

                    if enable_prefetch {
                        prefetch_dense_list(
                            &self.linear.linear,
                            &self.stream,
                            &[
                                &qsa.o_proj,
                                &lw.mlp_hc.input_mix_down,
                                &lw.mlp_hc.input_mix_up,
                            ],
                            Pace::Rate(attn_prefetch_rate),
                        )?;
                        prefetch_active = true;
                    }

                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    let idx_fp8 = self.indexer_mode.is_fp8();
                    if let Some(w) = verify_w {
                        let spec = batch_rt
                            .spec
                            .as_mut()
                            .context("batch spec runtime missing")?;
                        self.ops.qsa_indexer_update_k_batch_verify(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_k_norm,
                            &qsa_ptrs.idx_tail_ptrs,
                            &qsa_ptrs.k_comp_ptrs,
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            Some(&batch_rt.rope_deltas_dev),
                            &mut spec.qsa_idx_k_hist[qsa_idx],
                            batch,
                            w,
                            eps,
                            rope_theta,
                            idx_fp8,
                        )?;
                        if run_select {
                            self.ops.qsa_indexer_select_only_batch(
                                &self.aux_stream,
                                &self.scratch.idx_qk.slice(..rows * idx_dim),
                                &qsa.idx_q_norm,
                                &mut self.scratch.q_idx,
                                &qsa_ptrs.k_comp_ptrs,
                                &mut self.scratch.selected_groups,
                                &mut self.scratch.idx_scores,
                                &spec.row_slot_ids_dev,
                                &spec.row_positions_dev,
                                Some(&spec.row_rope_deltas_dev),
                                rows,
                                group_budget,
                                self.scratch.max_groups,
                                eps,
                                rope_theta,
                                idx_fp8,
                            )?;
                        }
                    } else {
                        self.ops.qsa_indexer_batch(
                            &self.aux_stream,
                            &self.scratch.idx_qk.slice(..rows * idx_dim),
                            &qsa.idx_q_norm,
                            &qsa.idx_k_norm,
                            &mut self.scratch.q_idx,
                            &qsa_ptrs.idx_tail_ptrs,
                            &qsa_ptrs.k_comp_ptrs,
                            &mut self.scratch.selected_groups,
                            &mut self.scratch.idx_scores,
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            Some(&batch_rt.rope_deltas_dev),
                            rows,
                            group_budget,
                            self.scratch.max_groups,
                            eps,
                            rope_theta,
                            run_select,
                            idx_fp8,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    qsa_idx += 1;

                    let (row_slots_dev, row_pos_dev, row_rd_dev) = if verify_w.is_some() {
                        let spec = batch_rt
                            .spec
                            .as_ref()
                            .context("batch spec runtime missing")?;
                        (
                            &spec.row_slot_ids_dev,
                            &spec.row_positions_dev,
                            &spec.row_rope_deltas_dev,
                        )
                    } else {
                        (
                            &batch_rt.slot_ids_dev,
                            &batch_rt.positions_dev,
                            &batch_rt.rope_deltas_dev,
                        )
                    };

                    match &qsa_ptrs.kv {
                        QsaKvBatchPtrs::Bf16 { k_ptrs, v_ptrs } => {
                            self.ops.qsa_prep_kv_batch(
                                &self.stream,
                                &self.scratch.qkv.slice(..rows * q_dim * 2),
                                &self.scratch.k_proj.slice(..rows * kv_dim),
                                &self.scratch.v_proj.slice(..rows * kv_dim),
                                &qsa.q_norm,
                                &qsa.k_norm,
                                &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                k_ptrs,
                                v_ptrs,
                                row_slots_dev,
                                row_pos_dev,
                                Some(row_rd_dev),
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                eps,
                                rope_theta,
                            )?;
                            if run_select {
                                self.stream.wait(&self.join_event)?;
                            }
                            self.ops.qsa_attention_batch(
                                &self.stream,
                                &self.scratch.z_or_q.slice(..rows * q_dim),
                                &self.scratch.core_or_gate.slice(..rows * q_dim),
                                k_ptrs,
                                v_ptrs,
                                &self.scratch.selected_groups,
                                &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                row_slots_dev,
                                row_pos_dev,
                                rows,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                group_budget,
                            )?;
                        }
                        QsaKvBatchPtrs::Quant {
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            nvfp4,
                        } => {
                            if *nvfp4 {
                                self.ops.qsa_prep_kv_nvfp4_batch(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                                    &self.scratch.k_proj.slice(..rows * kv_dim),
                                    &self.scratch.v_proj.slice(..rows * kv_dim),
                                    &qsa.q_norm,
                                    &qsa.k_norm,
                                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    row_slots_dev,
                                    row_pos_dev,
                                    Some(row_rd_dev),
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    eps,
                                    rope_theta,
                                )?;
                            } else {
                                self.ops.qsa_prep_kv_fp8_batch(
                                    &self.stream,
                                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                                    &self.scratch.k_proj.slice(..rows * kv_dim),
                                    &self.scratch.v_proj.slice(..rows * kv_dim),
                                    &qsa.q_norm,
                                    &qsa.k_norm,
                                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    row_slots_dev,
                                    row_pos_dev,
                                    Some(row_rd_dev),
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    eps,
                                    rope_theta,
                                )?;
                            }
                            if run_select {
                                self.stream.wait(&self.join_event)?;
                            }
                            let split = self.scratch.qsa_split.as_mut().context(
                                "qsa_split scratch required for quantized batched decode",
                            )?;
                            if *nvfp4 {
                                self.ops.qsa_attention_nvfp4_split_batch(
                                    &self.stream,
                                    &self.scratch.z_or_q.slice(..rows * q_dim),
                                    &self.scratch.core_or_gate.slice(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    &self.scratch.selected_groups,
                                    split,
                                    &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                    row_slots_dev,
                                    row_pos_dev,
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    group_budget,
                                )?;
                            } else {
                                self.ops.qsa_attention_fp8_split_batch(
                                    &self.stream,
                                    &self.scratch.z_or_q.slice(..rows * q_dim),
                                    &self.scratch.core_or_gate.slice(..rows * q_dim),
                                    k_q_ptrs,
                                    k_s_ptrs,
                                    v_q_ptrs,
                                    v_s_ptrs,
                                    &self.scratch.selected_groups,
                                    split,
                                    &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                                    row_slots_dev,
                                    row_pos_dev,
                                    rows,
                                    cfg.num_attention_heads,
                                    cfg.num_key_value_heads,
                                    group_budget,
                                    matches!(self.kv_mode, Qwen4KvMode::Fp8Host),
                                )?;
                            }
                        }
                    }

                    {
                        let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
                        let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
                        self.linear.run(
                            &self.stream,
                            &self.ops,
                            &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                            rows,
                            &mut self.fp8_scratch,
                        )?;
                    }
                    if !run_select {
                        self.stream.wait(&self.join_event)?;
                    }
                }
                _ => unreachable!("layer weight and batch pointer types always match"),
            }

            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].attn.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            let (mlp_prequant, mlp_inj_ready, mlp_inv_rms_ready) = if fuse_hc_batch {
                let want_quant =
                    self.linear.supports_mxfp8_prequant() && lw.mlp_hc.input_mix_down.is_fp8();
                let skip_hn = !cfg!(sm89) && want_quant && lw.mlp_hc.block_inject.is_some();
                let inj = lw
                    .mlp_hc
                    .block_inject
                    .as_ref()
                    .map(|w| (w, &mut self.scratch.hc_inj_logits));
                let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                if want_quant {
                    let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                    let (xq, xs) = &mut slots[0];
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        (!skip_hn).then_some(&mut hn_slice),
                        skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                        Some((xq, xs)),
                        inj,
                        rows,
                        eps,
                    )?;
                    (true, lw.mlp_hc.block_inject.is_some(), skip_hn)
                } else {
                    self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &lw.mlp_hc.hc_norm,
                        Some(&mut hn_slice),
                        None,
                        None,
                        inj,
                        rows,
                        eps,
                    )?;
                    (false, lw.mlp_hc.block_inject.is_some(), false)
                }
            } else {
                self.ops.hc_inject_rms_norm_1p(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    &lw.mlp_hc.hc_norm,
                    &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                    rows,
                    h,
                    cfg.hc_count,
                    eps,
                )?;
                (false, false, false)
            };

            Self::run_hc_inner_with_state(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &lw.mlp_hc,
                &mut self.scratch,
                rows,
                true,
                mlp_prequant,
                mlp_inj_ready,
                mlp_inv_rms_ready,
            )?;

            if enable_prefetch {
                if l + 1 < cfg.num_hidden_layers {
                    let next_lw = &self.weights.layers[l + 1];
                    prefetch_dense_list(
                        &self.linear.linear,
                        &self.stream,
                        &[
                            &next_lw.attn_hc.input_mix_down,
                            &next_lw.attn_hc.input_mix_up,
                        ],
                        Pace::Rate(prefetch_rate * 0.8),
                    )?;
                } else {
                    prefetch_final_hc_and_lm_head(
                        &self.linear.linear,
                        &self.stream,
                        &self.weights.final_hc,
                        &self.weights.lm_head,
                        Pace::Rate(prefetch_rate),
                    )?;
                }
                prefetch_active = true;
            }

            let moe = &lw.moe;
            let use_nvfp4_dedup = matches!(moe.routed, Qwen4RoutedExperts::Nvfp4 { .. })
                && (2..=32).contains(&rows)
                && cfg.num_experts == 256
                && cfg.num_experts_per_tok == 8
                && cfg.moe_intermediate_size == 512
                && h == 2048;
            let mut fused_shared_swiglu = false;
            let mut shared_forked = false;
            let mut did_router = false;
            {
                let x = self.scratch.mixed.slice(..rows * h);
                let mut router_out = self
                    .scratch
                    .router_logits
                    .slice_mut(..rows * cfg.num_experts);
                let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
                let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
                let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
                if let (Some(sg_bf), Some(su_bf)) =
                    (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
                {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(sg_bf, &x, &mut gate_out),
                            Bf16Proj::new(su_bf, &x, &mut up_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                } else if let (
                    Qwen4DenseMatrix::Fp8(sg_f),
                    Qwen4DenseMatrix::Fp8(su_f),
                    Qwen4DenseMatrix::Fp8(sd_f),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && h == 2048
                    && s_inter == 512
                    && rows <= 128
                {
                    // Run critical-path router logits first with full GPU bandwidth (no contention
                    // from 128-CTA shared expert), then fork shared gate+up+down on `aux_stream`
                    // to overlap with `moe_router_dedup_256` + `experts_gate_up` + `experts_down`.
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;

                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_fp8_rows(
                            &self.aux_stream,
                            &sg_f.q,
                            &sg_f.scale,
                            &su_f.q,
                            &su_f.scale,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_f.q.device_ptr(&self.aux_stream).0,
                            sd_f.scale.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_fp8_warp_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;
                } else if let (
                    Qwen4DenseMatrix::Nvfp4(sg_n),
                    Qwen4DenseMatrix::Nvfp4(su_n),
                    Qwen4DenseMatrix::Nvfp4(sd_n),
                ) = (
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ) && h == 2048
                    && s_inter == 512
                    && rows <= 128
                {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                    self.fork_event.record(&self.stream)?;
                    self.aux_stream.wait(&self.fork_event)?;
                    if use_nvfp4_dedup {
                        self.ops.moe_router_dedup_256(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            &mut self.scratch.moe_dedup_meta,
                            &mut self.scratch.moe_dedup_count,
                            rows,
                            cfg.norm_topk_prob,
                        )?;
                    } else {
                        self.ops.moe_router(
                            &self.stream,
                            &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                            &mut self.scratch.topk_ids,
                            &mut self.scratch.topk_weights,
                            rows,
                            cfg.num_experts,
                            cfg.num_experts_per_tok,
                            cfg.norm_topk_prob,
                        )?;
                    }
                    did_router = true;

                    {
                        let mut sh_act = self.scratch.shared_act.slice_mut(..rows * s_inter);
                        self.ops.shared_gate_up_swiglu_nvfp4_rows(
                            &self.aux_stream,
                            &sg_n.w,
                            &sg_n.s,
                            &sg_n.s2,
                            &su_n.w,
                            &su_n.s,
                            &su_n.s2,
                            &x,
                            &mut sh_act,
                            rows,
                            s_inter,
                        )?;
                    }
                    {
                        let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                        let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                        let seg = [(
                            sd_n.w.device_ptr(&self.aux_stream).0,
                            sd_n.s.device_ptr(&self.aux_stream).0,
                            sd_n.s2.device_ptr(&self.aux_stream).0,
                            out_sd.device_ptr_mut(&self.aux_stream).0,
                            h,
                        )];
                        self.ops.linear_nvfp4_mma_rows(
                            &self.aux_stream,
                            &seg,
                            x_sd.device_ptr(&self.aux_stream).0,
                            rows,
                            s_inter,
                        )?;
                    }
                    self.join_event.record(&self.aux_stream)?;
                    shared_forked = true;
                    fused_shared_swiglu = true;
                } else {
                    if h == 2048 && rows <= 128 {
                        self.ops.small_bf16_k2048_rows(
                            &self.stream,
                            &moe.gate,
                            &moe.shared_expert_gate,
                            &x,
                            &mut router_out,
                            &mut scalar_gate_out,
                            rows,
                            cfg.num_experts,
                            1,
                        )?;
                    } else {
                        self.linear.gemm_bf16(
                            &self.stream,
                            &mut [
                                Bf16Proj::new(&moe.gate, &x, &mut router_out),
                                Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                            ],
                            rows,
                        )?;
                    }
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
            }

            if !did_router {
                if use_nvfp4_dedup {
                    self.ops.moe_router_dedup_256(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        &mut self.scratch.moe_dedup_meta,
                        &mut self.scratch.moe_dedup_count,
                        rows,
                        cfg.norm_topk_prob,
                    )?;
                } else {
                    self.ops.moe_router(
                        &self.stream,
                        &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                        &mut self.scratch.topk_ids,
                        &mut self.scratch.topk_weights,
                        rows,
                        cfg.num_experts,
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?;
                }
            }
            if !fused_shared_swiglu {
                self.ops.swiglu(
                    &self.stream,
                    &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                    &self.scratch.shared_up_proj.slice(..rows * s_inter),
                    &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                    rows * s_inter,
                )?;
            }
            if !shared_forked {
                let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
                let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            let mut shared_ready = shared_forked.then_some(&self.join_event);
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_shared_only.as_ref())
            {
                if let Some(ev) = shared_ready.take() {
                    self.stream.wait(ev)?;
                }
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.shared_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }
            if use_nvfp4_dedup
                && let Qwen4RoutedExperts::Nvfp4 {
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                } = &moe.routed
            {
                self.ops.experts_nvfp4_dedup_with_wait(
                    &self.stream,
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.moe_dedup_meta,
                    &self.scratch.moe_dedup_count,
                    &self.scratch.topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.moe_down_part,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                    false,
                )?;
            } else {
                run_routed_experts(
                    &self.ops,
                    &self.stream,
                    &moe.routed,
                    l,
                    self.cpu_moe.as_mut(),
                    &self.scratch.mixed.slice(..rows * h),
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    &mut self.scratch.expert_mid,
                    &mut self.scratch.expert_group,
                    &self.scratch.shared_out.slice(..rows * h),
                    &self.scratch.shared_gate.slice(..rows),
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    rows,
                    cfg.num_experts_per_tok,
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    shared_ready,
                )?;
            }
            if let Some(edit) = self
                .abliteration
                .as_ref()
                .and_then(|a| a.layers[l].mlp_combined.as_ref())
            {
                self.ops.project_out_basis(
                    &self.stream,
                    &mut self.scratch.block_out.slice_mut(..rows * h),
                    &edit.basis,
                    rows,
                    h,
                    edit.rank,
                    edit.strength,
                )?;
            }

            let next_hc = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_none() {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                }
            } else {
                Some(&self.weights.final_hc)
            };
            if let Some(nhc) = next_hc {
                if fuse_hc_batch {
                    let want_quant =
                        self.linear.supports_mxfp8_prequant() && nhc.input_mix_down.is_fp8();
                    let skip_hn = !cfg!(sm89) && want_quant && nhc.block_inject.is_some();
                    let inj = nhc
                        .block_inject
                        .as_ref()
                        .map(|w| (w, &mut self.scratch.hc_inj_logits));
                    let mut hn_slice = self.scratch.hyper_normed.slice_mut(..rows * hc_h);
                    if want_quant {
                        let mut slots = self.fp8_scratch.split_slots_mut(rows, hc_h, 1)?;
                        let (xq, xs) = &mut slots[0];
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            (!skip_hn).then_some(&mut hn_slice),
                            skip_hn.then_some(&mut self.scratch.hc_inv_rms),
                            Some((xq, xs)),
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = true;
                        hyper_inv_rms_ready = skip_hn;
                    } else {
                        self.ops.hc_inject_rms_norm_1p_prefill_mxfp8(
                            &self.stream,
                            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                            &self.scratch.block_out.slice(..rows * h),
                            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                            &nhc.hc_norm,
                            Some(&mut hn_slice),
                            None,
                            None,
                            inj,
                            rows,
                            eps,
                        )?;
                        hyper_prequant_ready = false;
                        hyper_inv_rms_ready = false;
                    }
                    hyper_inj_ready = nhc.block_inject.is_some();
                } else {
                    self.ops.hc_inject_rms_norm_1p(
                        &self.stream,
                        &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                        &self.scratch.block_out.slice(..rows * h),
                        &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                        &nhc.hc_norm,
                        &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
                        rows,
                        h,
                        cfg.hc_count,
                        eps,
                    )?;
                    hyper_prequant_ready = false;
                    hyper_inj_ready = false;
                    hyper_inv_rms_ready = false;
                }
                hyper_normed_ready = true;
            } else {
                self.ops.hc_inject(
                    &self.stream,
                    &mut self.scratch.hyper.slice_mut(..rows * hc_h),
                    &self.scratch.block_out.slice(..rows * h),
                    &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
                    rows,
                    h,
                    cfg.hc_count,
                )?;
                hyper_normed_ready = false;
                hyper_prequant_ready = false;
                hyper_inj_ready = false;
                hyper_inv_rms_ready = false;
            }
        }
        if prefetch_active {
            self.linear.linear.join_prefetch(&self.stream)?;
        }

        // Save pre-final-HC `hyper` for all verified rows before final mixer so batched MTP sync
        // receives exact target hidden states for each stream's accepted prefix.
        if verify_w.is_some()
            && let Some(spec) = batch_rt.spec.as_mut()
        {
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut spec.verify_hyper.slice_mut(..rows * hc_h),
            )?;
        }

        // Final HC mixer + batched LM head (+ fused argmax when all_greedy).
        Self::run_hc_inner_with_state(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &self.weights.final_hc,
            &mut self.scratch,
            rows,
            hyper_normed_ready,
            hyper_prequant_ready,
            hyper_inj_ready,
            hyper_inv_rms_ready,
        )?;
        let (out_ids_buf, logits_opt) = if verify_w.is_some() {
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            (&mut spec.verify_preds_dev, &mut spec.verify_logits)
        } else {
            (&mut batch_rt.next_tokens_dev, &mut batch_rt.batch_logits)
        };
        let did_fused = if fused_argmax {
            let hidden_all = self.scratch.mixed.slice(..rows * h);
            let mut out_ids = out_ids_buf.slice_mut(..rows);
            self.linear.lm_head_argmax(
                &self.stream,
                &self.ops,
                &self.weights.lm_head,
                &hidden_all,
                &mut self.scratch.argmax_vals,
                &mut self.scratch.argmax_idxs,
                &mut out_ids,
                rows,
            )?
        } else {
            false
        };
        if !did_fused {
            let logits = logits_opt
                .as_mut()
                .context("batch logits must be allocated for non-fused LM head")?;
            {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut logits_all = logits.slice_mut(..rows * cfg.vocab_size);
                self.linear.run(
                    &self.stream,
                    &self.ops,
                    &mut [DenseProj::new(
                        &self.weights.lm_head,
                        &hidden_all,
                        &mut logits_all,
                    )],
                    rows,
                    &mut self.fp8_scratch,
                )?;
            }
            if fused_argmax {
                self.ops.argmax_bf16_rows(
                    &self.stream,
                    &logits.slice(..rows * cfg.vocab_size),
                    &mut out_ids_buf.slice_mut(..rows),
                    rows,
                    cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    /// Runs Qwen 4's bundled 1-layer MTP drafter across `batch` streams (`total_rows` rows,
    /// either uniform `1` row/stream for drafting or ragged variable rows/stream for post-verify
    /// MTP KV synchronization).
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        clippy::too_many_lines,
        reason = "mirrors mtp_forward across batched multi-slot QSA KV tables"
    )]
    fn mtp_forward_batch(
        &mut self,
        batch_rt: &mut BatchRuntime,
        total_rows: usize,
        num_streams: usize,
        is_ragged: bool,
        run_select: bool,
        save_hyper_out: bool,
        compute_logits: bool,
        fused_argmax: bool,
    ) -> anyhow::Result<()> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let eps = cfg.rms_norm_eps;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "rope_theta (1e7) fits cleanly in f32"
        )]
        let rope_theta = cfg.rope_parameters.rope_theta as f32;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let s_inter = cfg.shared_expert_intermediate_size;
        let rows = total_rows;

        let mtp_w = self
            .weights
            .mtp
            .as_ref()
            .context("MTP weights not loaded")?;
        let mtp = self.mtp.as_mut().context("MTP runtime not initialized")?;

        // 1. Dual-stream input fusion.
        self.ops.embed_only(
            &self.stream,
            self.weights.embed.slice(),
            &self.scratch.token_ids.slice(..rows),
            &mut mtp.embed_in.slice_mut(..rows * h),
            rows,
            h,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.embed_in.slice(..rows * h),
            &mtp_w.pre_fc_norm_embedding,
            &mut mtp.embed_norm.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;
        self.ops.rms_norm_1p(
            &self.stream,
            &mtp.hyper_in.slice(..rows * hc_h),
            &mtp_w.pre_fc_norm_hidden,
            &mut mtp.hyper_norm.slice_mut(..rows * hc_h),
            rows * cfg.hc_count,
            h,
            eps,
        )?;
        {
            let e_in = mtp.embed_norm.slice(..rows * h);
            let mut e_out = mtp.embed_proj.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_embedding, &e_in, &mut e_out)],
                rows,
                &mut self.fp8_scratch,
            )?;
            let h_in = mtp.hyper_norm.slice(..rows * hc_h);
            let mut h_out = mtp.hyper_proj.slice_mut(..rows * hc_h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&mtp_w.fc_hidden, &h_in, &mut h_out)],
                rows * cfg.hc_count,
                &mut self.fp8_scratch,
            )?;
        }
        self.ops.mtp_fuse_add(
            &self.stream,
            &mtp.hyper_proj.slice(..rows * hc_h),
            &mtp.embed_proj.slice(..rows * h),
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
        )?;

        // 2. Attention HC pre-mix + batched QSA layer 0.
        Self::run_hc(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.attn_hc,
            &mut self.scratch,
            rows,
        )?;
        let qsa = &mtp_w.attn;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut qp_out = self.scratch.qkv.slice_mut(..rows * q_dim * 2);
            let mut kp_out = self.scratch.k_proj.slice_mut(..rows * kv_dim);
            let mut vp_out = self.scratch.v_proj.slice_mut(..rows * kv_dim);
            let mut iq_out = self.scratch.idx_qk.slice_mut(..rows * idx_dim);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [
                    DenseProj::new(&qsa.q_proj, &x, &mut qp_out),
                    DenseProj::new(&qsa.k_proj, &x, &mut kp_out),
                    DenseProj::new(&qsa.v_proj, &x, &mut vp_out),
                    DenseProj::new(&qsa.idx_qk_proj, &x, &mut iq_out),
                ],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        let spec = batch_rt
            .spec
            .as_mut()
            .context("batch spec runtime missing")?;
        let (row_slots_dev, row_pos_dev, row_rd_dev) = if is_ragged {
            (
                &spec.row_slot_ids_dev,
                &spec.row_positions_dev,
                &spec.row_rope_deltas_dev,
            )
        } else {
            (
                &batch_rt.slot_ids_dev,
                &batch_rt.positions_dev,
                &batch_rt.rope_deltas_dev,
            )
        };
        let idx_fp8 = self.indexer_mode.is_fp8();
        if is_ragged {
            self.ops.qsa_indexer_update_k_ragged_batch(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_k_norm,
                &spec.mtp_qsa_ptrs.idx_tail_ptrs,
                &spec.mtp_qsa_ptrs.k_comp_ptrs,
                &batch_rt.slot_ids_dev,
                &batch_rt.positions_dev,
                Some(&batch_rt.rope_deltas_dev),
                &spec.row_starts_dev,
                &spec.row_counts_dev,
                num_streams,
                eps,
                rope_theta,
                idx_fp8,
            )?;
            if run_select {
                self.ops.qsa_indexer_select_only_batch(
                    &self.stream,
                    &self.scratch.idx_qk.slice(..rows * idx_dim),
                    &qsa.idx_q_norm,
                    &mut self.scratch.q_idx,
                    &spec.mtp_qsa_ptrs.k_comp_ptrs,
                    &mut self.scratch.selected_groups,
                    &mut self.scratch.idx_scores,
                    row_slots_dev,
                    row_pos_dev,
                    Some(row_rd_dev),
                    rows,
                    group_budget,
                    self.scratch.max_groups,
                    eps,
                    rope_theta,
                    idx_fp8,
                )?;
            }
        } else {
            self.ops.qsa_indexer_batch(
                &self.stream,
                &self.scratch.idx_qk.slice(..rows * idx_dim),
                &qsa.idx_q_norm,
                &qsa.idx_k_norm,
                &mut self.scratch.q_idx,
                &spec.mtp_qsa_ptrs.idx_tail_ptrs,
                &spec.mtp_qsa_ptrs.k_comp_ptrs,
                &mut self.scratch.selected_groups,
                &mut self.scratch.idx_scores,
                row_slots_dev,
                row_pos_dev,
                Some(row_rd_dev),
                rows,
                group_budget,
                self.scratch.max_groups,
                eps,
                rope_theta,
                run_select,
                idx_fp8,
            )?;
        }

        match &spec.mtp_qsa_ptrs.kv {
            QsaKvBatchPtrs::Bf16 { k_ptrs, v_ptrs } => {
                self.ops.qsa_prep_kv_batch(
                    &self.stream,
                    &self.scratch.qkv.slice(..rows * q_dim * 2),
                    &self.scratch.k_proj.slice(..rows * kv_dim),
                    &self.scratch.v_proj.slice(..rows * kv_dim),
                    &qsa.q_norm,
                    &qsa.k_norm,
                    &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                    &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                    k_ptrs,
                    v_ptrs,
                    row_slots_dev,
                    row_pos_dev,
                    Some(row_rd_dev),
                    rows,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    eps,
                    rope_theta,
                )?;
                if compute_logits || save_hyper_out {
                    self.ops.qsa_attention_batch(
                        &self.stream,
                        &self.scratch.z_or_q.slice(..rows * q_dim),
                        &self.scratch.core_or_gate.slice(..rows * q_dim),
                        k_ptrs,
                        v_ptrs,
                        &self.scratch.selected_groups,
                        &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                        row_slots_dev,
                        row_pos_dev,
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        group_budget,
                    )?;
                }
            }
            QsaKvBatchPtrs::Quant {
                k_q_ptrs,
                k_s_ptrs,
                v_q_ptrs,
                v_s_ptrs,
                nvfp4,
            } => {
                if *nvfp4 {
                    self.ops.qsa_prep_kv_nvfp4_batch(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        k_q_ptrs,
                        k_s_ptrs,
                        v_q_ptrs,
                        v_s_ptrs,
                        row_slots_dev,
                        row_pos_dev,
                        Some(row_rd_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                } else {
                    self.ops.qsa_prep_kv_fp8_batch(
                        &self.stream,
                        &self.scratch.qkv.slice(..rows * q_dim * 2),
                        &self.scratch.k_proj.slice(..rows * kv_dim),
                        &self.scratch.v_proj.slice(..rows * kv_dim),
                        &qsa.q_norm,
                        &qsa.k_norm,
                        &mut self.scratch.z_or_q.slice_mut(..rows * q_dim),
                        &mut self.scratch.core_or_gate.slice_mut(..rows * q_dim),
                        k_q_ptrs,
                        k_s_ptrs,
                        v_q_ptrs,
                        v_s_ptrs,
                        row_slots_dev,
                        row_pos_dev,
                        Some(row_rd_dev),
                        rows,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        eps,
                        rope_theta,
                    )?;
                }
                if compute_logits || save_hyper_out {
                    let split = self
                        .scratch
                        .qsa_split
                        .as_mut()
                        .context("qsa_split scratch required for quantized batched MTP")?;
                    if *nvfp4 {
                        self.ops.qsa_attention_nvfp4_split_batch(
                            &self.stream,
                            &self.scratch.z_or_q.slice(..rows * q_dim),
                            &self.scratch.core_or_gate.slice(..rows * q_dim),
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            &self.scratch.selected_groups,
                            split,
                            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                            row_slots_dev,
                            row_pos_dev,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            group_budget,
                        )?;
                    } else {
                        self.ops.qsa_attention_fp8_split_batch(
                            &self.stream,
                            &self.scratch.z_or_q.slice(..rows * q_dim),
                            &self.scratch.core_or_gate.slice(..rows * q_dim),
                            k_q_ptrs,
                            k_s_ptrs,
                            v_q_ptrs,
                            v_s_ptrs,
                            &self.scratch.selected_groups,
                            split,
                            &mut self.scratch.normed_or_attn.slice_mut(..rows * q_dim),
                            row_slots_dev,
                            row_pos_dev,
                            rows,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            group_budget,
                            matches!(self.kv_mode, Qwen4KvMode::Fp8Host),
                        )?;
                    }
                }
            }
        }
        // Sync-only ragged pass only needs KV + indexer populated; skip o_proj + MoE + LM head!
        if !compute_logits && !save_hyper_out {
            return Ok(());
        }

        {
            let x_o = self.scratch.normed_or_attn.slice(..rows * q_dim);
            let mut out_o = self.scratch.block_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&qsa.o_proj, &x_o, &mut out_o)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }

        self.ops.hc_inject_rms_norm_1p(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            &mtp_w.mlp_hc.hc_norm,
            &mut self.scratch.hyper_normed.slice_mut(..rows * hc_h),
            rows,
            h,
            cfg.hc_count,
            eps,
        )?;
        Self::run_hc_inner(
            &self.linear,
            &self.ops,
            &mut self.fp8_scratch,
            &self.stream,
            cfg,
            &mtp_w.mlp_hc,
            &mut self.scratch,
            rows,
            true,
        )?;

        // 3. MTP MoE layer.
        let moe = &mtp_w.moe;
        let use_nvfp4_dedup = matches!(moe.routed, Qwen4MtpRoutedExperts::Nvfp4 { .. })
            && (2..=64).contains(&rows)
            && cfg.num_experts == 256
            && cfg.num_experts_per_tok == 8
            && cfg.moe_intermediate_size == 512
            && h == 2048;
        let mut fused_shared_swiglu = false;
        {
            let x = self.scratch.mixed.slice(..rows * h);
            let mut router_out = self
                .scratch
                .router_logits
                .slice_mut(..rows * cfg.num_experts);
            let mut gate_out = self.scratch.shared_gate_proj.slice_mut(..rows * s_inter);
            let mut up_out = self.scratch.shared_up_proj.slice_mut(..rows * s_inter);
            let mut scalar_gate_out = self.scratch.shared_gate.slice_mut(..rows);
            if let (Some(sg_bf), Some(su_bf)) =
                (moe.shared_gate_proj.as_bf16(), moe.shared_up_proj.as_bf16())
            {
                self.linear.gemm_bf16(
                    &self.stream,
                    &mut [
                        Bf16Proj::new(&moe.gate, &x, &mut router_out),
                        Bf16Proj::new(sg_bf, &x, &mut gate_out),
                        Bf16Proj::new(su_bf, &x, &mut up_out),
                        Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                    ],
                    rows,
                )?;
            } else {
                if (1..=128).contains(&rows) && h == 2048 {
                    self.ops.small_bf16_k2048_rows(
                        &self.stream,
                        &moe.gate,
                        &moe.shared_expert_gate,
                        &x,
                        &mut router_out,
                        &mut scalar_gate_out,
                        rows,
                        cfg.num_experts,
                        1,
                    )?;
                } else {
                    self.linear.gemm_bf16(
                        &self.stream,
                        &mut [
                            Bf16Proj::new(&moe.gate, &x, &mut router_out),
                            Bf16Proj::new(&moe.shared_expert_gate, &x, &mut scalar_gate_out),
                        ],
                        rows,
                    )?;
                }
                if let (Qwen4DenseMatrix::Fp8(sg_f), Qwen4DenseMatrix::Fp8(su_f)) =
                    (&moe.shared_gate_proj, &moe.shared_up_proj)
                    && (1..=32).contains(&rows)
                    && h == 2048
                {
                    self.ops.shared_gate_up_swiglu_fp8_rows(
                        &self.stream,
                        &sg_f.q,
                        &sg_f.scale,
                        &su_f.q,
                        &su_f.scale,
                        &x,
                        &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                        rows,
                        s_inter,
                    )?;
                    fused_shared_swiglu = true;
                } else {
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [
                            DenseProj::new(&moe.shared_gate_proj, &x, &mut gate_out),
                            DenseProj::new(&moe.shared_up_proj, &x, &mut up_out),
                        ],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
            }
        }
        if use_nvfp4_dedup {
            self.ops.moe_router_dedup_256(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                &mut self.scratch.moe_dedup_meta,
                &mut self.scratch.moe_dedup_count,
                rows,
                cfg.norm_topk_prob,
            )?;
        } else {
            self.ops.moe_router(
                &self.stream,
                &self.scratch.router_logits.slice(..rows * cfg.num_experts),
                &mut self.scratch.topk_ids,
                &mut self.scratch.topk_weights,
                rows,
                cfg.num_experts,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
            )?;
        }
        if !fused_shared_swiglu {
            self.ops.swiglu(
                &self.stream,
                &self.scratch.shared_gate_proj.slice(..rows * s_inter),
                &self.scratch.shared_up_proj.slice(..rows * s_inter),
                &mut self.scratch.shared_act.slice_mut(..rows * s_inter),
                rows * s_inter,
            )?;
        }
        {
            let x_sd = self.scratch.shared_act.slice(..rows * s_inter);
            let mut out_sd = self.scratch.shared_out.slice_mut(..rows * h);
            self.linear.run(
                &self.stream,
                &self.ops,
                &mut [DenseProj::new(&moe.shared_down_proj, &x_sd, &mut out_sd)],
                rows,
                &mut self.fp8_scratch,
            )?;
        }
        if use_nvfp4_dedup
            && let Qwen4MtpRoutedExperts::Nvfp4 {
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
            } = &moe.routed
        {
            self.ops.experts_nvfp4_dedup_with_wait(
                &self.stream,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.moe_dedup_meta,
                &self.scratch.moe_dedup_count,
                &self.scratch.topk_weights,
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                down_w,
                down_s,
                down_s2,
                &mut self.scratch.expert_mid,
                &mut self.scratch.moe_down_part,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.moe_intermediate_size,
                h,
                None,
                false,
            )?;
        } else {
            run_mtp_routed_experts(
                &self.ops,
                &self.stream,
                &moe.routed,
                &self.scratch.mixed.slice(..rows * h),
                &self.scratch.topk_ids,
                &self.scratch.topk_weights,
                &mut self.scratch.expert_mid,
                &mut self.scratch.expert_group,
                &self.scratch.shared_out.slice(..rows * h),
                &self.scratch.shared_gate.slice(..rows),
                &mut self.scratch.block_out.slice_mut(..rows * h),
                rows,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                cfg.moe_intermediate_size,
                h,
                None,
            )?;
        }

        self.ops.hc_inject(
            &self.stream,
            &mut self.scratch.hyper.slice_mut(..rows * hc_h),
            &self.scratch.block_out.slice(..rows * h),
            &self.scratch.hc_inj_w.slice(..rows * cfg.hc_count),
            rows,
            h,
            cfg.hc_count,
        )?;
        if save_hyper_out {
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            self.stream.memcpy_dtod(
                &self.scratch.hyper.slice(..rows * hc_h),
                &mut spec.mtp_hyper_out.slice_mut(..rows * hc_h),
            )?;
        }

        if compute_logits {
            Self::run_hc(
                &self.linear,
                &self.ops,
                &mut self.fp8_scratch,
                &self.stream,
                cfg,
                &mtp_w.final_hc,
                &mut self.scratch,
                rows,
            )?;
            let spec = batch_rt
                .spec
                .as_mut()
                .context("batch spec runtime missing")?;
            let did_fused = if fused_argmax {
                let hidden_all = self.scratch.mixed.slice(..rows * h);
                let mut out_ids = spec.mtp_preds_dev.slice_mut(..rows);
                self.linear.lm_head_argmax(
                    &self.stream,
                    &self.ops,
                    &self.weights.lm_head,
                    &hidden_all,
                    &mut self.scratch.argmax_vals,
                    &mut self.scratch.argmax_idxs,
                    &mut out_ids,
                    rows,
                )?
            } else {
                false
            };
            if !did_fused {
                let logits = spec
                    .mtp_logits
                    .as_mut()
                    .context("mtp_logits must be allocated for non-fused batched MTP head")?;
                {
                    let hidden_all = self.scratch.mixed.slice(..rows * h);
                    let mut logits_all = logits.slice_mut(..rows * cfg.vocab_size);
                    self.linear.run(
                        &self.stream,
                        &self.ops,
                        &mut [DenseProj::new(
                            &self.weights.lm_head,
                            &hidden_all,
                            &mut logits_all,
                        )],
                        rows,
                        &mut self.fp8_scratch,
                    )?;
                }
                if fused_argmax {
                    self.ops.argmax_bf16_rows(
                        &self.stream,
                        &logits.slice(..rows * cfg.vocab_size),
                        &mut spec.mtp_preds_dev.slice_mut(..rows),
                        rows,
                        cfg.vocab_size,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Runs one lossless batched speculative round (batched bundled MTP + per-stream prompt lookup)
    /// across `slots` (`1..=max_batch`), drafting `k_draft` tokens per stream and verifying all
    /// `B * (k_draft + 1)` tokens in one captured target CUDA graph.
    ///
    /// # Errors
    ///
    /// Returns an error if `reserve_batch_spec` was not called, inputs are invalid, capacity is
    /// exceeded, or any CUDA operation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates batched MTP drafting, prompt lookup, target verify graph, multi-slot commit, and ragged MTP sync"
    )]
    pub fn step_batch_spec(
        &mut self,
        slots: &[usize],
        root_tokens: &[u32],
        k_draft: usize,
        samplings: &[Sampling],
    ) -> anyhow::Result<Vec<SpecStepResult>> {
        let batch = slots.len();
        ensure!(
            (1..=MAX_QWEN4_BATCH).contains(&batch),
            "step_batch_spec requires 1..={MAX_QWEN4_BATCH} slots, got {batch}"
        );
        ensure!(
            root_tokens.len() == batch && samplings.len() == batch,
            "step_batch_spec length mismatch"
        );
        if batch == 1 && slots[0] == 0 {
            return Ok(vec![self.spec_step(
                root_tokens[0],
                k_draft,
                samplings[0],
            )?]);
        }
        ensure!(
            (1..=MAX_QWEN4_DRAFT).contains(&k_draft),
            "step_batch_spec requires k_draft in 1..={MAX_QWEN4_DRAFT}, got {k_draft}"
        );
        let w = k_draft + 1;
        let verify_rows = batch * w;
        ensure!(
            verify_rows <= MAX_QWEN4_BATCH_VERIFY,
            "step_batch_spec batch={batch} x w={w} = {verify_rows} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})"
        );

        let mut batch_rt = self.batch.take().context("batch runtime not reserved")?;
        let res = (|| -> anyhow::Result<Vec<SpecStepResult>> {
            ensure!(
                batch <= batch_rt.max_batch,
                "step_batch_spec batch={batch} exceeds max_batch={}",
                batch_rt.max_batch
            );
            let max_vrows = batch_rt
                .spec
                .as_ref()
                .context("call reserve_batch_spec before step_batch_spec")?
                .max_verify_rows;
            ensure!(
                verify_rows <= max_vrows,
                "step_batch_spec verify_rows={verify_rows} exceeds reserved {max_vrows}"
            );

            let hc_h = self.config.hc_hidden_size();
            let vocab = self.config.vocab_size;
            let all_greedy = samplings.iter().all(Sampling::is_greedy);
            let mut seen = [false; MAX_QWEN4_BATCH];
            let mut slot_ids_h = [0i32; MAX_QWEN4_BATCH];
            let mut base_pos_h = [0i32; MAX_QWEN4_BATCH];
            let mut mtp_pos_h = [0i32; MAX_QWEN4_BATCH];
            let mut rope_deltas_h = [0i32; MAX_QWEN4_BATCH];
            let mut any_sparse_verify = false;
            let mut any_sparse_mtp = false;

            for (i, &s) in slots.iter().enumerate() {
                ensure!(s < batch_rt.max_batch, "slot {s} out of range");
                ensure!(!seen[s], "duplicate slot {s} in step_batch_spec");
                seen[s] = true;
                let (pos, rdelta) = if s == 0 {
                    (self.pos, self.rope_delta)
                } else {
                    (
                        batch_rt.extra_slots[s - 1].pos,
                        batch_rt.extra_slots[s - 1].rope_delta,
                    )
                };
                ensure!(
                    pos + w <= self.capacity,
                    "slot {s} pos {pos} + w={w} exceeds capacity {}",
                    self.capacity
                );
                let mpos = if s == 0 {
                    self.mtp.as_ref().expect("mtp present").pos
                } else {
                    batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].pos
                };
                if (pos + w) > self.config.indexer_budget {
                    any_sparse_verify = true;
                }
                if (mpos + w) > self.config.indexer_budget {
                    any_sparse_mtp = true;
                }
                slot_ids_h[i] = i32::try_from(s)?;
                base_pos_h[i] = i32::try_from(pos)?;
                mtp_pos_h[i] = i32::try_from(mpos)?;
                rope_deltas_h[i] = rdelta;
            }

            Self::ensure_batch_slots_mapped(
                self.kv_pools.as_ref(),
                &self.config,
                &self.stream,
                self.capacity,
                &mut self.layers,
                self.pos,
                self.slot0_active,
                &mut self.live_kv_key,
                &mut self.live_kv_mtp_pos,
                self.mtp.as_mut().map(|m| &mut m.state),
                &mut batch_rt.extra_slots,
                batch_rt.spec.as_mut().map(|sp| sp.extra_mtp.as_mut_slice()),
                slots,
                w,
            )?;

            let need_verify_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (verify_rows > 32 && !self.weights.lm_head.is_nvfp4());
            let need_mtp_logits = !all_greedy
                || self.linear.cublaslt.is_some()
                || self.weights.lm_head.k() != 2048
                || (batch > 32 && !self.weights.lm_head.is_nvfp4());
            if let Some(spec) = batch_rt.spec.as_mut() {
                if need_verify_logits
                    && spec
                        .verify_logits
                        .as_ref()
                        .is_none_or(|b| b.len() < verify_rows * vocab)
                {
                    spec.verify_logits = Some(self.stream.alloc_zeros::<bf16>(max_vrows * vocab)?);
                }
                if need_mtp_logits
                    && spec
                        .mtp_logits
                        .as_ref()
                        .is_none_or(|b| b.len() < batch * vocab)
                {
                    spec.mtp_logits = Some(
                        self.stream
                            .alloc_zeros::<bf16>(batch_rt.max_batch * vocab)?,
                    );
                }
            }

            // --------------------------------------------------------------
            // Phase A: Batched MTP step 0 (`T1`) + per-stream PromptLookup +
            //          batched MTP steps `1..k_draft` (captured CUDA graph).
            // --------------------------------------------------------------
            let any_lookup_cand = slots.iter().enumerate().any(|(i, &s)| {
                let pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                let pl = if s == 0 {
                    &self.mtp.as_ref().expect("mtp").prompt_lookup
                } else {
                    &batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].prompt_lookup
                };
                pl.has_candidate(pos, root_tokens[i], k_draft, true)
            });
            let zero_sync_greedy = all_greedy && !any_lookup_cand;

            self.stream.memcpy_htod(
                &slot_ids_h[..batch],
                &mut batch_rt.slot_ids_dev.slice_mut(..batch),
            )?;
            self.stream.memcpy_htod(
                &mtp_pos_h[..batch],
                &mut batch_rt.positions_dev.slice_mut(..batch),
            )?;
            self.stream.memcpy_htod(
                &rope_deltas_h[..batch],
                &mut batch_rt.rope_deltas_dev.slice_mut(..batch),
            )?;
            self.stream
                .memcpy_htod(root_tokens, &mut self.scratch.token_ids.slice_mut(..batch))?;
            if zero_sync_greedy {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream
                    .memcpy_htod(root_tokens, &mut spec.root_tokens_dev.slice_mut(..batch))?;
            }
            {
                let mtp = self.mtp.as_mut().expect("mtp present");
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.batch_ptr_copy_bf16(
                    &self.stream,
                    &spec.mtp_last_hyper_ptrs,
                    &batch_rt.slot_ids_dev,
                    &mut mtp.hyper_in,
                    &spec.row_src_dev,
                    batch,
                    hc_h,
                    false,
                )?;
            }

            let mkey = (batch, any_sparse_mtp, all_greedy);
            if !batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .mtp_step_graphs
                .contains_key(&mkey)
            {
                let label = format!("qwen4_batch_mtp_b{batch}_{any_sparse_mtp}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.mtp_forward_batch(
                        &mut batch_rt,
                        batch,
                        batch,
                        false,
                        any_sparse_mtp,
                        true,
                        true,
                        all_greedy,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                let graphs = &mut batch_rt.spec.as_mut().expect("spec").mtp_step_graphs;
                if graphs.len() >= MAX_BATCH_GRAPHS {
                    graphs.clear();
                }
                graphs.insert(mkey, graph);
            }
            batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .mtp_step_graphs
                .launch(&mkey)?;

            // Save post-step-0 MTP `idx_tail` for every slot in ONE launch.
            {
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.batch_ptr_pair_copy_bf16(
                    &self.stream,
                    &spec.mtp_idx_tail_ptrs,
                    &spec.mtp_idx_tail_post0_ptrs,
                    &batch_rt.slot_ids_dev,
                    batch,
                    4 * self.config.indexer_head_dim,
                )?;
            }

            let mut draft_matrix = vec![[0u32; MAX_QWEN4_DRAFT]; batch];
            let mut lookup_lens = vec![0usize; batch];
            let ran_extra_mtp_steps;

            if zero_sync_greedy {
                // Zero-sync GPU drafting: run all `k_draft` MTP steps back-to-back on GPU, pack
                // `[root, d0..dk-1]` on GPU, launch target verify, and sync ONCE after verify!
                {
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_dtod(
                        &spec.mtp_preds_dev.slice(..batch),
                        &mut spec.draft_tokens_dev.slice_mut(..batch),
                    )?;
                }
                ran_extra_mtp_steps = k_draft > 1;
                for step_i in 1..k_draft {
                    let mut step_pos = [0i32; MAX_QWEN4_BATCH];
                    for i in 0..batch {
                        step_pos[i] = mtp_pos_h[i] + i32::try_from(step_i)?;
                    }
                    self.stream.memcpy_htod(
                        &step_pos[..batch],
                        &mut batch_rt.positions_dev.slice_mut(..batch),
                    )?;
                    {
                        let mtp = self.mtp.as_mut().expect("mtp");
                        let spec = batch_rt.spec.as_ref().expect("spec");
                        self.stream.memcpy_dtod(
                            &spec.mtp_preds_dev.slice(..batch),
                            &mut self.scratch.token_ids.slice_mut(..batch),
                        )?;
                        self.stream.memcpy_dtod(
                            &spec.mtp_hyper_out.slice(..batch * hc_h),
                            &mut mtp.hyper_in.slice_mut(..batch * hc_h),
                        )?;
                    }
                    batch_rt
                        .spec
                        .as_ref()
                        .expect("spec")
                        .mtp_step_graphs
                        .launch(&mkey)?;
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_dtod(
                        &spec.mtp_preds_dev.slice(..batch),
                        &mut spec
                            .draft_tokens_dev
                            .slice_mut(step_i * batch..(step_i + 1) * batch),
                    )?;
                }
                let spec = batch_rt.spec.as_ref().expect("spec");
                self.ops.pack_batch_verify_tokens(
                    &self.stream,
                    &spec.root_tokens_dev,
                    &spec.draft_tokens_dev,
                    &mut self.scratch.token_ids,
                    batch,
                    k_draft,
                )?;
            } else {
                let mut t1_tokens = vec![0u32; batch];
                if all_greedy {
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    spec.mtp_preds_host
                        .copy_from_device(&self.stream, &spec.mtp_preds_dev.slice(..batch))?;
                    self.stream.synchronize()?;
                    t1_tokens.copy_from_slice(&spec.mtp_preds_host.as_slice()[..batch]);
                } else {
                    let pairs: Vec<(Sampling, usize)> = (0..batch)
                        .map(|i| (samplings[i], usize::try_from(base_pos_h[i]).unwrap_or(0)))
                        .collect();
                    self.sample_bufs.upload(&self.stream, &pairs)?;
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    let logits = spec.mtp_logits.as_ref().expect("mtp_logits");
                    self.sample.run_bf16(
                        &self.stream,
                        &logits.slice(..batch * vocab),
                        vocab,
                        vocab,
                        0.0,
                        &mut self.sample_bufs,
                        &mut spec.mtp_sample_out.slice_mut(..batch),
                    )?;
                    spec.mtp_sample_host
                        .copy_from_device(&self.stream, &spec.mtp_sample_out.slice(..batch))?;
                    self.stream.synchronize()?;
                    let raw = spec.mtp_sample_host.as_slice();
                    for i in 0..batch {
                        t1_tokens[i] = u32::try_from(raw[i])?;
                    }
                }
                for i in 0..batch {
                    draft_matrix[i][0] = t1_tokens[i];
                }

                // Check per-stream PromptLookup gated by T1.
                let mut all_lookup_full = true;
                for (i, &s) in slots.iter().enumerate() {
                    let pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                    let pl = if s == 0 {
                        &self.mtp.as_ref().expect("mtp").prompt_lookup
                    } else {
                        &batch_rt.spec.as_ref().expect("spec").extra_mtp[s - 1].prompt_lookup
                    };
                    if let Some((ldraft, llen)) =
                        pl.propose(pos, root_tokens[i], Some(t1_tokens[i]), k_draft)
                    {
                        let take = llen.min(k_draft);
                        draft_matrix[i][..take].copy_from_slice(&ldraft[..take]);
                        lookup_lens[i] = take;
                        if take < k_draft {
                            all_lookup_full = false;
                        }
                    } else {
                        all_lookup_full = false;
                    }
                }

                if k_draft > 1 && !all_lookup_full {
                    ran_extra_mtp_steps = true;
                    for step_i in 1..k_draft {
                        let mut step_pos = [0i32; MAX_QWEN4_BATCH];
                        for i in 0..batch {
                            step_pos[i] = mtp_pos_h[i] + i32::try_from(step_i)?;
                        }
                        self.stream.memcpy_htod(
                            &step_pos[..batch],
                            &mut batch_rt.positions_dev.slice_mut(..batch),
                        )?;
                        if all_greedy {
                            let spec = batch_rt.spec.as_ref().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_preds_dev.slice(..batch),
                                &mut self.scratch.token_ids.slice_mut(..batch),
                            )?;
                        } else {
                            let prev_toks: Vec<u32> =
                                (0..batch).map(|i| draft_matrix[i][step_i - 1]).collect();
                            self.stream.memcpy_htod(
                                &prev_toks,
                                &mut self.scratch.token_ids.slice_mut(..batch),
                            )?;
                        }
                        {
                            let mtp = self.mtp.as_mut().expect("mtp");
                            let spec = batch_rt.spec.as_ref().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_hyper_out.slice(..batch * hc_h),
                                &mut mtp.hyper_in.slice_mut(..batch * hc_h),
                            )?;
                        }
                        batch_rt
                            .spec
                            .as_ref()
                            .expect("spec")
                            .mtp_step_graphs
                            .launch(&mkey)?;
                        if all_greedy {
                            let spec = batch_rt.spec.as_mut().expect("spec");
                            self.stream.memcpy_dtod(
                                &spec.mtp_preds_dev.slice(..batch),
                                &mut spec
                                    .draft_tokens_dev
                                    .slice_mut(step_i * batch..(step_i + 1) * batch),
                            )?;
                        } else {
                            let pairs: Vec<(Sampling, usize)> = (0..batch)
                                .map(|i| {
                                    (
                                        samplings[i],
                                        usize::try_from(base_pos_h[i]).unwrap_or(0) + step_i,
                                    )
                                })
                                .collect();
                            self.sample_bufs.upload(&self.stream, &pairs)?;
                            let spec = batch_rt.spec.as_mut().expect("spec");
                            let logits = spec.mtp_logits.as_ref().expect("mtp_logits");
                            self.sample.run_bf16(
                                &self.stream,
                                &logits.slice(..batch * vocab),
                                vocab,
                                vocab,
                                0.0,
                                &mut self.sample_bufs,
                                &mut spec.mtp_sample_out.slice_mut(..batch),
                            )?;
                            spec.mtp_sample_host.copy_from_device(
                                &self.stream,
                                &spec.mtp_sample_out.slice(..batch),
                            )?;
                            self.stream.synchronize()?;
                            let raw = spec.mtp_sample_host.as_slice();
                            for i in 0..batch {
                                if step_i >= lookup_lens[i] {
                                    draft_matrix[i][step_i] = u32::try_from(raw[i])?;
                                }
                            }
                        }
                    }
                    if all_greedy {
                        let spec = batch_rt.spec.as_mut().expect("spec");
                        spec.draft_tokens_host.copy_from_device(
                            &self.stream,
                            &spec.draft_tokens_dev.slice(..k_draft * batch),
                        )?;
                        self.stream.synchronize()?;
                        let raw_d = spec.draft_tokens_host.as_slice();
                        for step_i in 1..k_draft {
                            for i in 0..batch {
                                if step_i >= lookup_lens[i] {
                                    draft_matrix[i][step_i] = raw_d[step_i * batch + i];
                                }
                            }
                        }
                    }
                } else {
                    ran_extra_mtp_steps = false;
                }
            }

            // --------------------------------------------------------------
            // Phase B: Batched target verify (`B * w` rows, captured graph).
            // --------------------------------------------------------------
            let mut verify_tokens = vec![0u32; verify_rows];
            let mut row_slot_ids_h = vec![0i32; verify_rows];
            let mut row_positions_h = vec![0i32; verify_rows];
            let mut row_rope_deltas_h = vec![0i32; verify_rows];
            for i in 0..batch {
                let r0 = i * w;
                verify_tokens[r0] = root_tokens[i];
                if !zero_sync_greedy {
                    verify_tokens[r0 + 1..r0 + w].copy_from_slice(&draft_matrix[i][..k_draft]);
                }
                for j in 0..w {
                    row_slot_ids_h[r0 + j] = slot_ids_h[i];
                    row_positions_h[r0 + j] = base_pos_h[i] + i32::try_from(j)?;
                    row_rope_deltas_h[r0 + j] = rope_deltas_h[i];
                }
            }
            if !zero_sync_greedy {
                self.stream.memcpy_htod(
                    &verify_tokens,
                    &mut self.scratch.token_ids.slice_mut(..verify_rows),
                )?;
            }
            if self.has_mmap_ple() {
                let slot_hists: Vec<[i64; 2]> = slots
                    .iter()
                    .map(|&s| {
                        if s == 0 {
                            self.ple_hist_host
                        } else {
                            batch_rt.extra_slots[s - 1].ple_hist_host
                        }
                    })
                    .collect();
                if zero_sync_greedy {
                    self.stage_ple_batch_verify_from_dev(&slot_hists, w)?;
                } else {
                    self.stage_ple_batch_verify(&verify_tokens, &slot_hists, w)?;
                }
            }
            self.stream.memcpy_htod(
                &base_pos_h[..batch],
                &mut batch_rt.positions_dev.slice_mut(..batch),
            )?;
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream.memcpy_htod(
                    &row_slot_ids_h,
                    &mut spec.row_slot_ids_dev.slice_mut(..verify_rows),
                )?;
                self.stream.memcpy_htod(
                    &row_positions_h,
                    &mut spec.row_positions_dev.slice_mut(..verify_rows),
                )?;
                self.stream.memcpy_htod(
                    &row_rope_deltas_h,
                    &mut spec.row_rope_deltas_dev.slice_mut(..verify_rows),
                )?;
                if spec.commit_pending {
                    self.stream.wait(&spec.commit_done)?;
                    spec.commit_pending = false;
                }
            }

            let vkey = (batch, w, any_sparse_verify, all_greedy);
            if !batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .verify_graphs
                .contains_key(&vkey)
            {
                let label =
                    format!("qwen4_batch_verify_b{batch}_w{w}_{any_sparse_verify}_{all_greedy}");
                let stream = Arc::clone(&self.stream);
                let graph = capture_graph(&stream, &label, || {
                    self.forward_batch_with(
                        &mut batch_rt,
                        batch,
                        Some(w),
                        any_sparse_verify,
                        all_greedy,
                    )
                })
                .with_context(|| format!("capturing {label}"))?;
                let graphs = &mut batch_rt.spec.as_mut().expect("spec").verify_graphs;
                if graphs.len() >= MAX_BATCH_GRAPHS {
                    graphs.clear();
                }
                graphs.insert(vkey, graph);
            }
            batch_rt
                .spec
                .as_ref()
                .expect("spec")
                .verify_graphs
                .launch(&vkey)?;

            let mut target_preds = vec![0u32; verify_rows];
            if all_greedy {
                let spec = batch_rt.spec.as_mut().expect("spec");
                if zero_sync_greedy {
                    spec.draft_tokens_host.copy_from_device(
                        &self.stream,
                        &spec.draft_tokens_dev.slice(..k_draft * batch),
                    )?;
                }
                spec.verify_preds_host
                    .copy_from_device(&self.stream, &spec.verify_preds_dev.slice(..verify_rows))?;
                self.stream.synchronize()?;
                target_preds.copy_from_slice(&spec.verify_preds_host.as_slice()[..verify_rows]);
                if zero_sync_greedy {
                    let raw_d = spec.draft_tokens_host.as_slice();
                    for i in 0..batch {
                        let r0 = i * w;
                        for step_i in 0..k_draft {
                            let tok = raw_d[step_i * batch + i];
                            draft_matrix[i][step_i] = tok;
                            verify_tokens[r0 + 1 + step_i] = tok;
                        }
                    }
                }
            } else {
                let pairs: Vec<(Sampling, usize)> = (0..verify_rows)
                    .map(|r| {
                        let b = r / w;
                        (
                            samplings[b],
                            usize::try_from(row_positions_h[r]).unwrap_or(0),
                        )
                    })
                    .collect();
                self.sample_bufs.upload(&self.stream, &pairs)?;
                let spec = batch_rt.spec.as_mut().expect("spec");
                let logits = spec.verify_logits.as_ref().expect("verify_logits");
                self.sample.run_bf16(
                    &self.stream,
                    &logits.slice(..verify_rows * vocab),
                    vocab,
                    vocab,
                    0.0,
                    &mut self.sample_bufs,
                    &mut spec.verify_sample_out.slice_mut(..verify_rows),
                )?;
                spec.verify_sample_host
                    .copy_from_device(&self.stream, &spec.verify_sample_out.slice(..verify_rows))?;
                self.stream.synchronize()?;
                let raw = spec.verify_sample_host.as_slice();
                for r in 0..verify_rows {
                    target_preds[r] = u32::try_from(raw[r])?;
                }
            }

            // --------------------------------------------------------------
            // Phase C: Per-stream accept/reject + concurrent multi-slot target
            //          commit (`commit_stream`) + ragged MTP KV sync (`self.stream`).
            // --------------------------------------------------------------
            let mut results = Vec::with_capacity(batch);
            let mut keep_h = [0i32; MAX_QWEN4_BATCH];
            let mut last_hyper_rows_h = [0i32; MAX_QWEN4_BATCH];
            let mut sync_tokens = Vec::new();
            let mut sync_row_slots = Vec::new();
            let mut sync_row_pos = Vec::new();
            let mut sync_stream_slots = Vec::new();
            let mut sync_stream_base_pos = Vec::new();
            let mut sync_stream_starts = Vec::new();
            let mut sync_stream_counts = Vec::new();
            let mut sync_hyper_src_rows = Vec::new();
            let mut any_sparse_sync = false;

            for (i, &s) in slots.iter().enumerate() {
                let r0 = i * w;
                let mut acc = 0usize;
                while acc < k_draft && target_preds[r0 + acc] == draft_matrix[i][acc] {
                    acc += 1;
                }
                let bonus = target_preds[r0 + acc];
                let keep = acc + 1;
                keep_h[i] = i32::try_from(keep)?;
                last_hyper_rows_h[i] = i32::try_from(r0 + (keep - 1))?;

                let mut emitted = Vec::with_capacity(keep);
                emitted.extend_from_slice(&draft_matrix[i][..acc]);
                emitted.push(bonus);

                let old_pos = usize::try_from(base_pos_h[i]).unwrap_or(0);
                let mtp_base_pos = usize::try_from(mtp_pos_h[i]).unwrap_or(0);
                if s == 0 {
                    self.pos = old_pos + keep;
                    for &tok in &verify_tokens[r0..r0 + keep] {
                        self.ple_hist_host = [self.ple_hist_host[1], i64::from(tok)];
                    }
                    let mtp = self.mtp.as_mut().expect("mtp");
                    mtp.pos = mtp_base_pos + keep;
                    if lookup_lens[i] > 0 {
                        mtp.prompt_lookup
                            .record_lookup_round(lookup_lens[i], acc.min(lookup_lens[i]));
                    } else {
                        mtp.prompt_lookup.record_mtp_round();
                    }
                    mtp.prompt_lookup
                        .observe_slice(&verify_tokens[r0..r0 + keep]);
                } else {
                    let ex = &mut batch_rt.extra_slots[s - 1];
                    ex.pos = old_pos + keep;
                    for &tok in &verify_tokens[r0..r0 + keep] {
                        ex.ple_hist_host = [ex.ple_hist_host[1], i64::from(tok)];
                    }
                    let em = &mut batch_rt.spec.as_mut().expect("spec").extra_mtp[s - 1];
                    em.pos = mtp_base_pos + keep;
                    if lookup_lens[i] > 0 {
                        em.prompt_lookup
                            .record_lookup_round(lookup_lens[i], acc.min(lookup_lens[i]));
                    } else {
                        em.prompt_lookup.record_mtp_round();
                    }
                    em.prompt_lookup
                        .observe_slice(&verify_tokens[r0..r0 + keep]);
                }

                if acc > 0 {
                    let start_row = i32::try_from(sync_tokens.len())?;
                    let post0_mpos = mtp_base_pos + 1;
                    if (post0_mpos + acc) > self.config.indexer_budget {
                        any_sparse_sync = true;
                    }
                    sync_stream_slots.push(slot_ids_h[i]);
                    sync_stream_base_pos.push(i32::try_from(post0_mpos)?);
                    sync_stream_starts.push(start_row);
                    sync_stream_counts.push(i32::try_from(acc)?);
                    for (j, &tok) in draft_matrix[i].iter().enumerate().take(acc) {
                        sync_tokens.push(tok);
                        sync_row_slots.push(slot_ids_h[i]);
                        sync_row_pos.push(i32::try_from(post0_mpos + j)?);
                        sync_hyper_src_rows.push(i32::try_from(r0 + j)?);
                    }
                }

                results.push(SpecStepResult {
                    tokens: emitted,
                    drafted: k_draft,
                    accepted: acc,
                });
            }

            // Update each slot's `last_target_hyper` and restore `idx_tail_post0` on `self.stream`
            // in single batched launches, then queue ragged MTP KV sync BEFORE target state commit
            // so MTP's small opening kernels aren't starved by the multi-slot GDN commit replay.
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                self.stream.memcpy_htod(
                    &last_hyper_rows_h[..batch],
                    &mut spec.row_src_dev.slice_mut(..batch),
                )?;
                self.ops.batch_ptr_copy_bf16(
                    &self.stream,
                    &spec.mtp_last_hyper_ptrs,
                    &batch_rt.slot_ids_dev,
                    &mut spec.verify_hyper,
                    &spec.row_src_dev,
                    batch,
                    hc_h,
                    true,
                )?;
                if ran_extra_mtp_steps {
                    self.ops.batch_ptr_pair_copy_bf16(
                        &self.stream,
                        &spec.mtp_idx_tail_post0_ptrs,
                        &spec.mtp_idx_tail_ptrs,
                        &batch_rt.slot_ids_dev,
                        batch,
                        4 * self.config.indexer_head_dim,
                    )?;
                }
            }

            // Ragged MTP KV sync for all accepted draft pairs (`acc > 0`) on `self.stream`.
            let sync_total = sync_tokens.len();
            if sync_total > 0 {
                let n_sync_streams = sync_stream_slots.len();
                self.stream.memcpy_htod(
                    &sync_tokens,
                    &mut self.scratch.token_ids.slice_mut(..sync_total),
                )?;
                self.stream.memcpy_htod(
                    &sync_stream_slots,
                    &mut batch_rt.slot_ids_dev.slice_mut(..n_sync_streams),
                )?;
                self.stream.memcpy_htod(
                    &sync_stream_base_pos,
                    &mut batch_rt.positions_dev.slice_mut(..n_sync_streams),
                )?;
                let sync_stream_rd: Vec<i32> = sync_stream_slots
                    .iter()
                    .map(|&s| {
                        let s = usize::try_from(s).unwrap_or(0);
                        if s == 0 {
                            self.rope_delta
                        } else {
                            batch_rt.extra_slots[s - 1].rope_delta
                        }
                    })
                    .collect();
                self.stream.memcpy_htod(
                    &sync_stream_rd,
                    &mut batch_rt.rope_deltas_dev.slice_mut(..n_sync_streams),
                )?;
                let sync_row_rd: Vec<i32> = sync_row_slots
                    .iter()
                    .map(|&s| {
                        let s = usize::try_from(s).unwrap_or(0);
                        if s == 0 {
                            self.rope_delta
                        } else {
                            batch_rt.extra_slots[s - 1].rope_delta
                        }
                    })
                    .collect();
                {
                    let mtp = self.mtp.as_mut().expect("mtp");
                    let spec = batch_rt.spec.as_mut().expect("spec");
                    self.stream.memcpy_htod(
                        &sync_row_slots,
                        &mut spec.row_slot_ids_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_row_pos,
                        &mut spec.row_positions_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_row_rd,
                        &mut spec.row_rope_deltas_dev.slice_mut(..sync_total),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_stream_starts,
                        &mut spec.row_starts_dev.slice_mut(..n_sync_streams),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_stream_counts,
                        &mut spec.row_counts_dev.slice_mut(..n_sync_streams),
                    )?;
                    self.stream.memcpy_htod(
                        &sync_hyper_src_rows,
                        &mut spec.row_src_dev.slice_mut(..sync_total),
                    )?;
                    self.ops.batch_gather_rows_bf16(
                        &self.stream,
                        &spec.verify_hyper,
                        &mut mtp.hyper_in,
                        &spec.row_src_dev,
                        sync_total,
                        hc_h,
                    )?;
                }
                self.mtp_forward_batch(
                    &mut batch_rt,
                    sync_total,
                    n_sync_streams,
                    true,
                    any_sparse_sync,
                    false,
                    false,
                    true,
                )?;
            }

            // Launch multi-slot target GDN, QSA, and PLE commits concurrently on `commit_stream`
            // (overlaps with ragged MTP KV sync above AND next round's Phase A MTP drafting;
            // awaited via `commit_done` before next Phase B target verify or state reset).
            {
                let spec = batch_rt.spec.as_mut().expect("spec");
                let cs = &spec.commit_stream;
                cs.memcpy_htod(
                    &slot_ids_h[..batch],
                    &mut spec.commit_slot_ids_dev.slice_mut(..batch),
                )?;
                cs.memcpy_htod(
                    &base_pos_h[..batch],
                    &mut spec.commit_base_pos_dev.slice_mut(..batch),
                )?;
                cs.memcpy_htod(&keep_h[..batch], &mut spec.keep_dev.slice_mut(..batch))?;
                self.ops.gdn_commit_replay_multi_slot(
                    cs,
                    &spec.gdn_commit_ptrs,
                    spec.gdn_rec_k.len(),
                    &spec.commit_slot_ids_dev,
                    &spec.keep_dev,
                    batch,
                    w,
                    self.config.linear_conv_dim(),
                    self.config.linear_num_key_heads,
                    self.config.linear_num_value_heads,
                    self.gdn_state_mode.kernel_fmt(),
                )?;
                self.ops.qsa_indexer_commit_batch(
                    cs,
                    &spec.qsa_commit_ptrs,
                    spec.qsa_idx_k_hist.len(),
                    &spec.commit_slot_ids_dev,
                    &spec.commit_base_pos_dev,
                    &spec.keep_dev,
                    batch,
                    w,
                )?;
                if let Some(ple_x_hist) = &spec.ple_x_hist {
                    cs.memcpy_htod(
                        &verify_tokens,
                        &mut spec.commit_token_ids_dev.slice_mut(..verify_rows),
                    )?;
                    for l in 0..self.config.num_hidden_layers {
                        if let (Some(hist_ptrs), Some(conv_ptrs)) = (
                            batch_rt.ple_hist_ptrs[l].as_ref(),
                            batch_rt.ple_conv_ptrs[l].as_ref(),
                        ) {
                            self.ops.ple_commit_batch(
                                cs,
                                ple_x_hist,
                                &spec.commit_token_ids_dev.slice(..verify_rows),
                                conv_ptrs,
                                hist_ptrs,
                                &spec.commit_slot_ids_dev,
                                &spec.keep_dev,
                                batch,
                                w,
                                hc_h,
                            )?;
                        }
                    }
                }
                spec.commit_done.record(cs)?;
                spec.commit_pending = true;
            }

            Ok(results)
        })();
        self.batch = Some(batch_rt);
        res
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

    fn spec_step_slot0(
        &mut self,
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
