//! DeepSeek-V4.1 CUDA engine definition, initialization, streaming loader, and accessors.

use super::dfly2::Dsv41CudaDfly2;
use super::dspark::Dsv41CudaDSpark;
use super::graphs::{Dsv41CudaGraphCache, dsv41_cuda_graph_env_enabled};
use super::hybrid_moe::{
    Dsv41HybridMoeStats, GpuT16ExpertCache, HostT16MmapPool, HybridHostScratch,
    HybridPrefetchResources, accumulate_dsv41_hybrid_stats, plan_hybrid_slots_from_reader,
    plan_hybrid_slots_in_memory,
};
use super::kernels::Dsv41CudaKernels;
use super::loader::{
    PinnedStreamUploader, RopeTableGpu, upload_head_from_reader, upload_layer_from_reader,
};
use super::state::{Dsv41CudaState, GpuLayerKvState, GpuScratchArena};
use super::weights::{
    Dsv41CudaMemStats, Dsv41EmbedStore, GpuAbsVqCodebooks, GpuHeadWeight, GpuLayerWeights,
};
use super::{Dsv41CudaOptions, bf16_bits_slice_to_f32, f32_slice_to_bf16_bits};
use crate::absvq::dequant_nvfp4_row;
use crate::dosa_indexer::DosaIndexerConfig;
use crate::dosa_indexer::cuda::CudaDosaIndexerKernels;
use crate::dsv41::cpu::precompute_rope_inv_freq;
use crate::dsv41::quant_manifest::Dsv41QuantManifest;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{
    Dfly2TargetLayerContext, Dsv41CaptureOpts, Dsv41Config, Dsv41Dfly2TargetState,
    Dsv41ExpertWeight, Dsv41ModelWeights, Dsv41MtpLayerWeights, Dsv41StageOutput, Dsv41StepOutput,
};
use crate::engram::{EngramDiskStore, NgramHashState, load_or_build_compressed_token_map};
use crate::gpu::Gpu;
use crate::nvfp4_host::bf16_bits_to_f32;
use crate::prompt_lookup::PROMPT_LOOKUP_BURST_MAX_DRAFT;
use crate::turboquant::TurboQuantFormat;
use crate::turboquant_cuda::{CudaTurboQuantKernels, TURBOQUANT_CUDA_HEAD_DIM};
use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaSlice;
#[cfg(test)]
use cudarc::driver::DevicePtr as _;
use half::bf16;
use siphon_kernels::{CanonicalBundleSpec, CanonicalMoeKind, canonical_bundle_spec_for_dsv41};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

// ---------------------------------------------------------------------------
// 5. DeepSeek-V4.1 CUDA Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GpuForwardMode {
    /// Public API: returns host `Vec<f32>` logits, `final_norm_hidden`, and `dspark_main_hidden`.
    HostFull,
    /// GPU-resident greedy decode/prefill: `laminar_argmax_f32` on last row (`4 B` DtoH).
    GpuArgmaxLast,
    /// GPU-resident greedy verify: `laminar_argmax_f32` on all `seq_len` rows (`4 * seq_len B`).
    GpuArgmaxAll,
    /// GPU-resident stochastic decode/prefill: downloads last row logits only; taps stay on GPU.
    GpuLogitsLast,
    /// GPU-resident stochastic verify: downloads all rows logits; taps stay on GPU.
    GpuLogitsAll,
}

pub(super) struct FastStageResult {
    pub(super) output: Dsv41StageOutput,
    pub(super) argmax_tokens: Vec<u32>,
}

pub(super) enum Dsv41DsparkSource {
    InMemory(Vec<Dsv41MtpLayerWeights>),
    StreamingDir(PathBuf),
}

/// Live NVIDIA CUDA engine for a full DeepSeek-V4.1 model or pipeline stage `[stage_start..stage_end)`.
///
/// Retains **zero** host `Vec<u8>` layer weights after GPU upload (critical for 121 GiB unified-RAM
/// systems like DGX Spark where double-buffering 105 GiB of host + device weights would OOM!).
pub struct Dsv41CudaEngine {
    pub(super) gpu: Gpu,
    pub(super) bundle_spec: CanonicalBundleSpec,
    pub(super) kernels: Arc<RwLock<Arc<Dsv41CudaKernels>>>,
    pub(super) kernel_generation: AtomicU64,
    pub(super) config: Dsv41Config,
    pub(super) stage_start: usize,
    pub(super) stage_end: usize,
    pub(super) options: Dsv41CudaOptions,
    engram_cache_bytes: usize,
    pub(super) engram_token_map: Option<(Vec<i32>, usize)>,
    pub(super) dspark_source: Option<Dsv41DsparkSource>,
    pub(super) embed: Option<Dsv41EmbedStore>,
    /// Declared BEFORE `layers` so the background prefetch worker exits and synchronizes
    /// `prefetch_stream` before GPU expert slabs drop.
    pub(super) hybrid_prefetch: Option<HybridPrefetchResources>,
    pub(super) layers: Vec<GpuLayerWeights>,
    pub(super) final_norm: Option<CudaSlice<u16>>,
    pub(super) head: Option<GpuHeadWeight>,
    pub(super) ones_hc_dim: CudaSlice<u16>,
    pub(super) absvq_cbs: GpuAbsVqCodebooks,
    pub(super) swa_rope: Mutex<RopeTableGpu>,
    pub(super) compress_rope: Mutex<RopeTableGpu>,
    pub(super) dosa_cfg: DosaIndexerConfig,
    pub(super) dosa_kernels: Mutex<Option<Arc<CudaDosaIndexerKernels>>>,
    pub(super) turboquant_kernels: Mutex<Option<Arc<CudaTurboQuantKernels>>>,
}

impl Dsv41CudaEngine {
    /// Uploads `weights` (for the stage range `weights.stage_start..weights.stage_end`) onto CUDA
    /// device `device_ordinal` with default options (`Dsv41CudaOptions::for_config`).
    pub fn new(weights: Arc<Dsv41ModelWeights>, device_ordinal: usize) -> Result<Self> {
        let opts = Dsv41CudaOptions::for_config(&weights.config);
        Self::new_with_options(weights, device_ordinal, opts)
    }

    /// Uploads `weights` onto CUDA device `device_ordinal` with explicit [`Dsv41CudaOptions`]
    /// (`kv_nvfp4`, `int8_lm_head`, `host_embed`). Drops all host layer weights after upload.
    #[expect(
        clippy::too_many_lines,
        clippy::needless_pass_by_value,
        reason = "uploads stage weights onto CUDA while keeping ergonomic Arc<Dsv41ModelWeights> API parity with Dsv41CudaEngine::new"
    )]
    pub fn new_with_options(
        weights: Arc<Dsv41ModelWeights>,
        device_ordinal: usize,
        options: Dsv41CudaOptions,
    ) -> Result<Self> {
        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1"))?;
        let stream = gpu.stream();
        let cfg = weights.config.clone();

        // Detect exact MoE expert formats across backbone AND built-in DSpark `mtp.*` layers.
        let mut has_bf16_exp = false;
        let mut has_absvq = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4_pe = false;
        let inspect_exp =
            |ew: &Dsv41ExpertWeight, bf: &mut bool, av: &mut bool, mx: &mut bool, nv: &mut bool| {
                match ew {
                    Dsv41ExpertWeight::Bf16 { .. } => *bf = true,
                    Dsv41ExpertWeight::AbsVq4d256 { .. }
                    | Dsv41ExpertWeight::AbsVq4096 { .. }
                    | Dsv41ExpertWeight::AbsVq8d256 { .. }
                    | Dsv41ExpertWeight::AbsVq8d16 { .. }
                    | Dsv41ExpertWeight::QtipV2K3 { .. }
                    | Dsv41ExpertWeight::QtipV2K4 { .. }
                    | Dsv41ExpertWeight::QtipV2K5 { .. }
                    | Dsv41ExpertWeight::QtipV2K6 { .. }
                    | Dsv41ExpertWeight::QtipV2K7 { .. }
                    | Dsv41ExpertWeight::T16K2 { .. }
                    | Dsv41ExpertWeight::T16K3 { .. }
                    | Dsv41ExpertWeight::T16K4 { .. }
                    | Dsv41ExpertWeight::T16K5 { .. }
                    | Dsv41ExpertWeight::T16K6 { .. }
                    | Dsv41ExpertWeight::T16K7 { .. }
                    | Dsv41ExpertWeight::T16K8 { .. } => {
                        *av = true;
                    }
                    Dsv41ExpertWeight::Mxfp4 { .. } => *mx = true,
                    Dsv41ExpertWeight::Nvfp4 { .. } => *nv = true,
                }
            };
        for lw in &weights.layers {
            inspect_exp(
                &lw.ffn.experts_w1,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w2,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w3,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        for mtp in &weights.mtp {
            inspect_exp(
                &mtp.ffn.experts_w1,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &mtp.ffn.experts_w2,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &mtp.ffn.experts_w3,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
        if has_bf16_exp && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
            bundle_spec.moe = CanonicalMoeKind::All;
        }
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        let embed = weights
            .embed
            .as_ref()
            .map(|e| Dsv41EmbedStore::from_linear(stream, e, options.host_embed))
            .transpose()?;

        let hybrid_plan = plan_hybrid_slots_in_memory(&cfg, &weights.layers, options);
        let mut gpu_layers = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            gpu_layers.push(GpuLayerWeights::upload_with_hybrid_slots(
                stream,
                &cfg,
                lw,
                hybrid_plan.slots_for(lw.layer_id),
            )?);
        }

        let final_norm = weights
            .norm
            .as_ref()
            .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
            .transpose()?;
        let head = weights
            .head
            .as_ref()
            .map(|h| GpuHeadWeight::upload(stream, h, options.int8_lm_head))
            .transpose()?;

        let dspark_source = if !weights.mtp.is_empty() && cfg.dspark_block_size > 0 {
            Some(Dsv41DsparkSource::InMemory(weights.mtp.clone()))
        } else {
            None
        };

        Self::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg,
            weights.stage_start,
            weights.stage_end,
            options,
            0,
            weights.engram_token_map.clone(),
            dspark_source,
            embed,
            gpu_layers,
            final_norm,
            head,
        )
    }

    /// Streams a raw or packed (`dsv41_quant.json`) DeepSeek-V4.1 checkpoint (or pipeline stage)
    /// **1 layer at a time** from disk directly onto CUDA device `device_ordinal`, immediately
    /// dropping each host layer after upload (`~105 GiB` peak unified RAM instead of `~210 GiB`!).
    pub fn load_dir_streaming(
        dir: &Path,
        stage_range: Option<(usize, usize)>,
        engram_cache_bytes: usize,
        device_ordinal: usize,
    ) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(dir)?;
        let opts = Dsv41CudaOptions::for_config(&cfg);
        Self::load_dir_streaming_with_options(
            dir,
            stage_range,
            engram_cache_bytes,
            device_ordinal,
            opts,
        )
    }

    /// Streaming 1-layer-at-a-time CUDA loader with explicit [`Dsv41CudaOptions`] (`kv_nvfp4`,
    /// `int8_lm_head`, `host_embed`). Overlaps NVMe read-ahead (`POSIX_FADV_WILLNEED` +
    /// `MADV_WILLNEED`) for layer `L + 1` with CUDA upload of layer `L`, skips unused `vision.*`
    /// shards completely, and evicts finished shards via `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`.
    #[expect(
        clippy::too_many_lines,
        reason = "streams embed, pipelined 1-layer-at-a-time GPU uploads with 1-shard lookahead, norm/head, and Engram disk handles"
    )]
    pub fn load_dir_streaming_with_options(
        dir: &Path,
        stage_range: Option<(usize, usize)>,
        engram_cache_bytes: usize,
        device_ordinal: usize,
        options: Dsv41CudaOptions,
    ) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(dir)?;
        let manifest = Dsv41QuantManifest::load_optional(dir)?;
        let (stage_start, stage_end) = match stage_range.or_else(|| manifest.as_ref()?.stage) {
            Some((s, e)) => {
                ensure!(
                    s < e && e <= cfg.num_hidden_layers,
                    "invalid stage range ({s}, {e}) for num_hidden_layers={}",
                    cfg.num_hidden_layers
                );
                (s, e)
            }
            None => (0, cfg.num_hidden_layers),
        };

        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1"))?;
        let stream = gpu.stream();
        let mut reader = SafetensorsShardIndex::open(dir)?;
        let mut uploader = PinnedStreamUploader::new(stream)?;

        // Detect exact MoE expert formats from headers + manifest alone (0 weight bytes loaded!).
        let (has_bf16_exp, has_absvq, has_mxfp4, has_nvfp4_pe) =
            reader.detect_dsv41_moe_families(stage_start, stage_end, &cfg, manifest.as_ref());
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
        if has_bf16_exp && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
            bundle_spec.moe = CanonicalMoeKind::All;
        }
        let kernels = Arc::new(Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?);

        let is_first = stage_start == 0;
        let is_last = stage_end == cfg.num_hidden_layers;

        // Embed: default `host_embed = true` keeps `1.32 GiB` BF16 table zero-copy host-mmapped
        // (`0 B` GPU VRAM!); `host_embed = false` streams to GPU via pinned double-buffered DMA.
        let embed = if (is_first || is_last) && reader.contains("embed.weight") {
            let store = Dsv41EmbedStore::from_reader(
                stream,
                &mut uploader,
                &mut reader,
                "embed",
                options.host_embed,
            )?;
            if !options.host_embed {
                uploader.flush()?;
                stream.synchronize()?;
                let keep = reader.shard_paths_needed_after(stage_start, stage_end, is_last);
                reader.evict_shard_files_not_in(&keep);
            }
            Some(store)
        } else {
            None
        };

        // Open EngramDiskStore only for Engram layers owned by this stage. Optional NVMe Engram
        // shards (`engram-layer-*.safetensors`) may be excluded from lighter checkpoints; when
        // absent, fall back cleanly to running without Engram lookup.
        let stage_engram_layers: Vec<usize> = cfg
            .engram_layer_ids
            .iter()
            .copied()
            .filter(|&l| l >= stage_start && l < stage_end)
            .collect();
        let engram_store = if stage_engram_layers.is_empty() {
            None
        } else if let Ok(store) =
            EngramDiskStore::open_from_dir(dir, &stage_engram_layers, engram_cache_bytes)
        {
            Some(Arc::new(store))
        } else {
            eprintln!("[dsv41] optional Engram shards absent; running without Engram lookup");
            None
        };
        let engram_token_map = if engram_store.is_none() {
            None
        } else {
            let (map, csize) = load_or_build_compressed_token_map(dir)?;
            if cfg.engram_compressed_vocab_size > 0 {
                ensure!(
                    csize == cfg.engram_compressed_vocab_size,
                    "Engram compressed_vocab_size mismatch: built {csize} vs config.json {}",
                    cfg.engram_compressed_vocab_size
                );
            }
            Some((map, csize))
        };
        let active_engram_cache = if engram_store.is_none() {
            0
        } else {
            engram_cache_bytes
        };

        // Plan hybrid GPU+CPU `T16` expert slot budgets before streaming layers (auto-enables on
        // 32 GB GPUs when routed `T16` experts do not fit in 88% of free VRAM).
        let hybrid_plan = plan_hybrid_slots_from_reader(
            stream,
            &reader,
            stage_start,
            stage_end,
            &cfg,
            manifest.as_ref(),
            options,
        );
        let mut hybrid_mmap_pool = HostT16MmapPool::default();
        if !hybrid_plan.slots_by_layer.is_empty() {
            hybrid_mmap_pool.load_hot_order_optional(dir);
        }

        // Stream 1 decoder layer at a time via multi-threaded `pread` into double-buffered 32 MiB
        // pinned host buffers overlapped with `cuMemcpyHtoDAsync_v2`, evicting each finished chunk
        // and finished shard (`POSIX_FADV_DONTNEED`) — while preserving shards mmapped by
        // `HostT16MmapPool` so routed `T16` experts stay warm in DDR5 page cache.
        let mut gpu_layers = Vec::with_capacity(stage_end - stage_start);
        for l in stage_start..stage_end {
            let gpu_layer = upload_layer_from_reader(
                stream,
                &mut uploader,
                &mut reader,
                l,
                &cfg,
                manifest.as_ref(),
                engram_store.as_ref(),
                &stage_engram_layers,
                &mut hybrid_mmap_pool,
                hybrid_plan.slots_for(l),
            )?;
            gpu_layers.push(gpu_layer);
            if !hybrid_mmap_pool.pinned_paths().is_empty() {
                reader.mark_shards_retained(hybrid_mmap_pool.pinned_paths());
            }
            uploader.flush()?;
            stream.synchronize()?;
            let mut keep = reader.shard_paths_needed_after(l + 1, stage_end, is_last);
            keep.extend(hybrid_mmap_pool.pinned_paths().iter().cloned());
            reader.evict_shard_files_not_in(&keep);
        }

        let final_norm = if is_last {
            let norm_host = reader.load_f32_vec("norm.weight")?;
            Some(stream.clone_htod(&f32_slice_to_bf16_bits(&norm_host))?)
        } else {
            None
        };
        let head = if is_last {
            Some(upload_head_from_reader(
                stream,
                &mut uploader,
                &mut reader,
                "head",
                options.int8_lm_head,
            )?)
        } else {
            None
        };
        uploader.flush()?;
        drop(uploader);
        stream.synchronize()?;
        reader.evict_all_shard_files();
        let total_hybrid_host_bytes: u64 = gpu_layers
            .iter()
            .filter_map(|l| l.ffn.hybrid_cache.as_deref())
            .map(GpuT16ExpertCache::host_store_bytes)
            .sum();
        if total_hybrid_host_bytes > 0 {
            hybrid_mmap_pool.spawn_willneed_warmup(total_hybrid_host_bytes);
        }

        let has_mtp = is_last
            && cfg.dspark_block_size > 0
            && cfg.num_nextn_predict_layers > 0
            && reader.contains("mtp.0.attn_norm.weight");
        let dspark_source = has_mtp.then(|| Dsv41DsparkSource::StreamingDir(dir.to_path_buf()));

        Self::finish_init(
            gpu,
            bundle_spec,
            kernels,
            cfg,
            stage_start,
            stage_end,
            options,
            active_engram_cache,
            engram_token_map,
            dspark_source,
            embed,
            gpu_layers,
            final_norm,
            head,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "shared constructor finalizer")]
    pub(super) fn finish_init(
        gpu: Gpu,
        bundle_spec: CanonicalBundleSpec,
        kernels: Arc<Dsv41CudaKernels>,
        config: Dsv41Config,
        stage_start: usize,
        stage_end: usize,
        options: Dsv41CudaOptions,
        engram_cache_bytes: usize,
        engram_token_map: Option<(Vec<i32>, usize)>,
        dspark_source: Option<Dsv41DsparkSource>,
        embed: Option<Dsv41EmbedStore>,
        layers: Vec<GpuLayerWeights>,
        final_norm: Option<CudaSlice<u16>>,
        head: Option<GpuHeadWeight>,
    ) -> Result<Self> {
        let stream = gpu.stream();
        let hc = config.hc_mult;
        let d = config.hidden_size;
        let ones_hc = vec![bf16::ONE.to_bits(); hc * d];
        let ones_hc_dim = stream.clone_htod(&ones_hc)?;
        let absvq_cbs = GpuAbsVqCodebooks::upload(stream)?;

        let swa_inv = precompute_rope_inv_freq(
            config.qk_rope_head_dim,
            config.rope_theta,
            0,
            1.0,
            config.rope_scaling.beta_fast,
            config.rope_scaling.beta_slow,
        );
        let comp_inv = precompute_rope_inv_freq(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            config.rope_scaling.original_max_position_embeddings,
            config.rope_scaling.factor,
            config.rope_scaling.beta_fast,
            config.rope_scaling.beta_slow,
        );
        let init_rope = config.max_position_embeddings.clamp(256, 4096);
        let swa_rope = RopeTableGpu::new(stream, swa_inv, init_rope)?;
        let compress_rope = RopeTableGpu::new(stream, comp_inv, init_rope)?;
        let max_hybrid_exp_bytes = layers
            .iter()
            .filter_map(|l| l.ffn.hybrid_cache.as_deref())
            .map(GpuT16ExpertCache::max_expert_bytes)
            .max()
            .unwrap_or(0);
        let hybrid_prefetch = if max_hybrid_exp_bytes > 0 {
            Some(HybridPrefetchResources::new(stream, max_hybrid_exp_bytes)?)
        } else {
            None
        };

        let mut options = options;
        if options.kv_turboquant.is_none() && config.head_dim == TURBOQUANT_CUDA_HEAD_DIM {
            options.kv_turboquant = TurboQuantFormat::from_env();
        }
        if options.kv_turboquant.is_some() {
            ensure!(
                config.head_dim == TURBOQUANT_CUDA_HEAD_DIM,
                "kv_turboquant requires head_dim == 512 (got {})",
                config.head_dim
            );
            options.kv_nvfp4 = false;
        }

        Ok(Self {
            gpu,
            bundle_spec,
            kernels: Arc::new(RwLock::new(kernels)),
            kernel_generation: AtomicU64::new(0),
            config,
            stage_start,
            stage_end,
            options,
            engram_cache_bytes,
            engram_token_map,
            dspark_source,
            embed,
            hybrid_prefetch,
            layers,
            final_norm,
            head,
            ones_hc_dim,
            absvq_cbs,
            swa_rope: Mutex::new(swa_rope),
            compress_rope: Mutex::new(compress_rope),
            dosa_cfg: DosaIndexerConfig::from_env(),
            dosa_kernels: Mutex::new(None),
            turboquant_kernels: Mutex::new(None),
        })
    }

    /// Returns the active DoSA++ sparse-indexer A/B configuration (`SIPHON_INDEXER_DOSA`).
    #[must_use]
    pub const fn dosa_indexer_config(&self) -> DosaIndexerConfig {
        self.dosa_cfg
    }

    /// Overrides the DoSA++ sparse-indexer configuration on this engine (useful for A/B tests).
    pub const fn set_dosa_indexer_config(&mut self, cfg: DosaIndexerConfig) {
        self.dosa_cfg = cfg;
    }

    pub(super) fn get_or_compile_dosa_kernels(&self) -> Result<Arc<CudaDosaIndexerKernels>> {
        let mut guard = self.dosa_kernels.lock().expect("dosa_kernels mutex");
        if let Some(ref k) = *guard {
            return Ok(Arc::clone(k));
        }
        let compiled = Arc::new(CudaDosaIndexerKernels::compile_and_load(
            self.gpu.context(),
            &self.gpu.arch_caps(),
        )?);
        *guard = Some(Arc::clone(&compiled));
        Ok(compiled)
    }

    #[must_use]
    pub const fn config(&self) -> &Dsv41Config {
        &self.config
    }

    #[must_use]
    pub const fn stage_start(&self) -> usize {
        self.stage_start
    }

    #[must_use]
    pub const fn stage_end(&self) -> usize {
        self.stage_end
    }

    #[must_use]
    pub const fn options(&self) -> Dsv41CudaOptions {
        self.options
    }

    #[must_use]
    pub fn has_engram(&self) -> bool {
        self.layers.iter().any(|l| l.engram.is_some())
    }

    #[must_use]
    pub const fn has_dspark(&self) -> bool {
        self.dspark_source.is_some()
    }

    /// Returns `true` if any layer in this stage runs Hybrid GPU+CPU `T16` MoE execution.
    #[must_use]
    pub fn has_hybrid_moe(&self) -> bool {
        self.layers.iter().any(|l| l.ffn.hybrid_cache.is_some())
    }

    /// Returns aggregated Hybrid GPU+CPU `T16` MoE residency and hit-rate stats, or `None` when
    /// running 100% full-VRAM.
    #[must_use]
    pub fn hybrid_moe_stats(&self) -> Option<Dsv41HybridMoeStats> {
        if !self.has_hybrid_moe() {
            return None;
        }
        let mut stats = Dsv41HybridMoeStats {
            slots_per_layer_min: usize::MAX,
            ..Dsv41HybridMoeStats::default()
        };
        for l in &self.layers {
            if let Some(ref cache) = l.ffn.hybrid_cache {
                accumulate_dsv41_hybrid_stats(cache, &mut stats);
            }
        }
        if stats.num_hybrid_layers == 0 {
            return None;
        }
        Some(stats)
    }

    /// Resets per-layer Hybrid GPU+CPU `T16` MoE hit/miss/prefetch counters.
    pub fn reset_hybrid_moe_stats(&self) {
        for l in &self.layers {
            if let Some(ref cache) = l.ffn.hybrid_cache {
                cache.reset_stats();
            }
        }
    }

    #[must_use]
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    #[must_use]
    pub fn kernels(&self) -> Arc<Dsv41CudaKernels> {
        Arc::clone(&self.kernels.read().expect("kernels rwlock"))
    }

    #[must_use]
    pub const fn embed_store(&self) -> Option<&Dsv41EmbedStore> {
        self.embed.as_ref()
    }

    /// Hot-reloads Laminar CUDA kernels via `cuModuleLoadData` while keeping 100% of GPU weights
    /// resident (**ZERO** weight reallocation, **ZERO** weight reload, `< 50 ms`).
    ///
    /// - `jit_dir = Some(dir)`: loads updated `.cubin`/`.ptx` (or compiles `.cu` via NVRTC/`nvcc`)
    ///   from `dir`, atomically swaps `self.kernels`, and drops the previous `CudaModule`.
    /// - `jit_dir = None`: re-reads fresh from `KernelJitCache::default_root()` (picking up any
    ///   updated `.cubin` written into the cache directory!).
    pub fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<()> {
        self.reload_kernels_shared(jit_dir)
    }

    /// Shared-reference variant of [`Self::reload_kernels`] usable when the engine is held behind
    /// `Arc<Dsv41CudaEngine>` (e.g. inside `Dsv41CudaSpecSession` or `Dsv41Stage0Server`).
    pub fn reload_kernels_shared(&self, jit_dir: Option<&Path>) -> Result<()> {
        // Ensure no in-flight kernels on our stream still reference the outgoing `CudaModule`.
        self.gpu.stream().synchronize()?;
        let existing_glue = Arc::clone(&self.kernels().glue);
        let new_kernels = Dsv41CudaKernels::compile_and_load_with_dir(
            self.gpu.context(),
            &self.gpu.arch_caps(),
            &self.bundle_spec,
            jit_dir,
            Some(&existing_glue),
        )?;
        // Atomic swap: new `CudaModule` is fully loaded BEFORE old `Arc<Dsv41CudaKernels>` drops.
        let mut guard = self.kernels.write().expect("kernels rwlock");
        let _old = std::mem::replace(&mut *guard, Arc::new(new_kernels));
        drop(guard);
        // Invalidate all cached CUDA graphs across all states bound to this engine so subsequent
        // steps automatically re-capture fresh graphs referencing the reloaded `CudaModule`.
        self.kernel_generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Computes exact GPU & host memory residency breakdown for `[dsv41-mem]` logging.
    #[must_use]
    pub fn mem_stats(
        &self,
        state: Option<&Dsv41CudaState>,
        dspark: Option<&Dsv41CudaDSpark>,
        dfly2: Option<&Dsv41CudaDfly2>,
    ) -> Dsv41CudaMemStats {
        let layers_bytes: u64 = self.layers.iter().map(GpuLayerWeights::gpu_bytes).sum();
        let embed_gpu_bytes = self.embed.as_ref().map_or(0, Dsv41EmbedStore::gpu_bytes);
        let host_embed_bytes = self.embed.as_ref().map_or(0, Dsv41EmbedStore::host_bytes);
        let embed_mode = self
            .embed
            .as_ref()
            .map_or("none", Dsv41EmbedStore::mode_label);
        let norm_bytes = self
            .final_norm
            .as_ref()
            .map_or(0, |b| (b.len() * size_of::<u16>()) as u64);
        let head_bytes = self.head.as_ref().map_or(0, GpuHeadWeight::gpu_bytes);
        let misc_bytes = (self.ones_hc_dim.len() * size_of::<u16>()) as u64
            + self.absvq_cbs.gpu_bytes()
            + self.swa_rope.lock().expect("swa_rope lock").gpu_bytes()
            + self
                .compress_rope
                .lock()
                .expect("compress_rope lock")
                .gpu_bytes();
        let gpu_backbone_bytes =
            layers_bytes + embed_gpu_bytes + norm_bytes + head_bytes + misc_bytes;
        let gpu_drafter_bytes = dspark.map_or(0, Dsv41CudaDSpark::gpu_bytes)
            + dfly2.map_or(0, Dsv41CudaDfly2::gpu_bytes);
        let gpu_kv_bytes = state.map_or(0, Dsv41CudaState::gpu_kv_bytes);
        let gpu_scratch_bytes = state.map_or(0, Dsv41CudaState::gpu_scratch_bytes);
        Dsv41CudaMemStats {
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            gpu_backbone_bytes,
            gpu_drafter_bytes,
            gpu_kv_bytes,
            gpu_scratch_bytes,
            host_embed_bytes,
            embed_mode,
            engram_lru_bytes: self.engram_cache_bytes as u64,
        }
    }

    #[cfg(test)]
    pub(crate) fn first_layer_weight_ptr(&self) -> u64 {
        self.layers
            .first()
            .map_or(0, |l| l.attn_norm.device_ptr(self.gpu.stream()).0)
    }

    #[cfg(test)]
    pub(crate) fn bundle_spec(&self) -> &CanonicalBundleSpec {
        &self.bundle_spec
    }

    /// Allocates fresh per-sequence GPU KV / Compressor / Indexer / Engram state + persistent
    /// scratch arena for this stage.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates per-layer KV, undo, alt-tree staging, and scratch arena state in one constructor"
    )]
    pub fn new_state(&self) -> Result<Dsv41CudaState> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let init_undo_steps = PROMPT_LOOKUP_BURST_MAX_DRAFT + 1;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut win_undo_gpu = Vec::with_capacity(self.layers.len());
        let mut win_undo_nibbles = Vec::with_capacity(self.layers.len());
        let mut win_undo_scales = Vec::with_capacity(self.layers.len());
        let mut alt_tree_wkv_gpu = Vec::with_capacity(self.layers.len());
        let mut alt_tree_wkv_nibbles = Vec::with_capacity(self.layers.len());
        let mut alt_tree_wkv_scales = Vec::with_capacity(self.layers.len());
        let half_hd = cfg.head_dim / 2;
        let n_blk_hd = cfg.head_dim / 16;
        for l in self.stage_start..self.stage_end {
            layers.push(GpuLayerKvState::new(
                stream,
                cfg,
                l,
                self.options.kv_nvfp4,
                self.options.kv_turboquant,
            )?);
            win_undo_gpu.push(stream.alloc_zeros::<u16>(init_undo_steps * cfg.head_dim)?);
            alt_tree_wkv_gpu.push(stream.alloc_zeros::<u16>(cfg.head_dim)?);
            let has_win_nvfp4 = self.options.kv_nvfp4 && cfg.compress_ratio(l) > 0;
            win_undo_nibbles.push(stream.alloc_zeros::<u8>(if has_win_nvfp4 {
                (init_undo_steps * half_hd).max(1)
            } else {
                1
            })?);
            win_undo_scales.push(stream.alloc_zeros::<u8>(if has_win_nvfp4 {
                (init_undo_steps * n_blk_hd).max(1)
            } else {
                1
            })?);
            alt_tree_wkv_nibbles.push(stream.alloc_zeros::<u8>(if has_win_nvfp4 {
                half_hd.max(1)
            } else {
                1
            })?);
            alt_tree_wkv_scales.push(stream.alloc_zeros::<u8>(if has_win_nvfp4 {
                n_blk_hd.max(1)
            } else {
                1
            })?);
        }
        let max_engram_in = self
            .layers
            .iter()
            .filter_map(|l| l.engram.as_ref().map(|e| e.in_dim))
            .max()
            .unwrap_or(0);
        let scratch = Box::new(GpuScratchArena::new(stream, cfg, max_engram_in, 16)?);
        let has_stage_engram = self.has_engram();
        let engram_hash = if has_stage_engram {
            let layout = cfg
                .engram_layout()?
                .ok_or_else(|| anyhow::anyhow!("engram layer present without valid layout"))?;
            let (token_map, compressed_vocab) = self
                .engram_token_map
                .clone()
                .ok_or_else(|| anyhow::anyhow!("missing engram_token_map"))?;
            Some(NgramHashState::new(
                layout,
                token_map,
                compressed_vocab,
                cfg.engram_pad_token_id,
            )?)
        } else {
            None
        };
        let d = cfg.hidden_size;
        let n_dspark_targets = cfg.dspark_target_layer_ids.len();
        let kgen = self.kernel_generation.load(Ordering::Acquire);
        let is_hybrid = self.has_hybrid_moe();
        let max_topk = cfg
            .num_experts_per_tok
            .max(cfg.dspark_num_experts_per_tok)
            .max(1);
        let hybrid_host = if is_hybrid {
            Some(HybridHostScratch::new(
                stream,
                scratch.cap_seq,
                max_topk,
                d,
            )?)
        } else {
            None
        };
        Ok(Dsv41CudaState {
            stream: Arc::clone(stream),
            seq_len: 0,
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            hidden_size: d,
            layers,
            scratch,
            hybrid_host,
            win_undo_gpu,
            win_undo_q_gpu: win_undo_nibbles,
            win_undo_s_gpu: win_undo_scales,
            win_undo_gen: 0,
            alt_tree_wkv_gpu,
            alt_tree_wkv_q_gpu: alt_tree_wkv_nibbles,
            alt_tree_wkv_s_gpu: alt_tree_wkv_scales,
            prev_win_undo_gpu: Vec::new(),
            prev_win_undo_q_gpu: Vec::new(),
            prev_win_undo_s_gpu: Vec::new(),
            cuda_graph_enabled: dsv41_cuda_graph_env_enabled(),
            graph_cache: Dsv41CudaGraphCache::new(kgen),
            engram_hash,
            dfly2_last_topk_idxs: BTreeMap::new(),
            dfly2_last_topk_idxs_gpu: BTreeMap::new(),
            dfly2_prev_topk_gpu: BTreeMap::new(),
            dfly2_topk_history_gpu: BTreeMap::new(),
            dfly2_last_final_norm_hidden: Vec::new(),
            last_final_norm_gpu: stream.alloc_zeros::<u16>(d)?,
            prev_final_norm_gpu: stream.alloc_zeros::<u16>(d)?,
            last_dspark_tap_gpu: stream.alloc_zeros::<u16>((n_dspark_targets * d).max(1))?,
            last_snapshot: None,
            prev_snapshot: None,
        })
    }

    /// Convenience wrapper for full-model CUDA forward (`stage_start == 0`, `stage_end == n_layers`).
    pub fn forward_tokens_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: &[u32],
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        self.forward_stage_cuda(state, Some(input_ids), None, start_pos, capture)
    }

    /// Builds a host-side DFly-2 target context snapshot from GPU `state` (for host parity / CPU
    /// drafter inspection). GPU-resident [`Dsv41CudaDfly2`] reads GPU KV caches directly without
    /// calling this method!
    #[expect(
        clippy::too_many_lines,
        reason = "builds host-side DFly-2 target snapshot from BF16 or packed NVFP4 GPU caches"
    )]
    pub fn build_dfly2_target_state(
        &self,
        state: &Dsv41CudaState,
        target_kv_layers: &[usize],
        target_index_layers: &[usize],
    ) -> Result<Dsv41Dfly2TargetState> {
        let cfg = &self.config;
        let stream = self.gpu.stream();
        let hd = cfg.head_dim;
        ensure!(
            target_kv_layers.len() == target_index_layers.len(),
            "target_kv_layers len ({}) != target_index_layers len ({})",
            target_kv_layers.len(),
            target_index_layers.len()
        );
        let mut layer_contexts = Vec::with_capacity(target_kv_layers.len());
        for (&kv_layer, &idx_layer) in target_kv_layers.iter().zip(target_index_layers) {
            ensure!(
                kv_layer >= state.stage_start && kv_layer < state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                state.stage_start,
                state.stage_end
            );
            let local_kv = kv_layer - state.stage_start;
            let ls = &state.layers[local_kv];
            let win = ls.window_size;
            let win_len = state.seq_len.min(win);
            let win_bf16 = stream.clone_dtoh(&ls.window_kv_gpu)?;

            let mut keys = Vec::new();
            let mut num_keys = 0usize;
            if state.seq_len <= win {
                for slot in 0..win_len {
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            } else {
                let oldest = state.seq_len % win;
                for off in 0..win {
                    let slot = (oldest + off) % win;
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            }

            if let Some(kv_src_id) = cfg.kv_source_for_layer(kv_layer) {
                let idxs_vec: Vec<u32> = if let Some(host_idxs) =
                    state.dfly2_last_topk_idxs.get(&idx_layer)
                {
                    host_idxs.clone()
                } else if let Some((gpu_buf, len)) = state.dfly2_last_topk_idxs_gpu.get(&idx_layer)
                    && *len > 0
                {
                    stream
                        .clone_dtoh(&gpu_buf.slice(0..*len))?
                        .into_iter()
                        .filter_map(|v| u32::try_from(v).ok())
                        .collect()
                } else {
                    Vec::new()
                };
                if !idxs_vec.is_empty() {
                    let src_local = kv_src_id - state.stage_start;
                    let src_ls = &state.layers[src_local];
                    let comp_len = src_ls.compress_len;
                    let half_d = hd / 2;
                    let n_blk = hd / 16;
                    let mut deq_tmp = vec![0.0f32; hd];
                    for idx_u32 in idxs_vec {
                        let idx = idx_u32 as usize;
                        if idx < comp_len {
                            if src_ls.kv_nvfp4 {
                                let q_row = stream.clone_dtoh(
                                    &src_ls
                                        .compress_kv_q_gpu
                                        .slice(idx * half_d..(idx + 1) * half_d),
                                )?;
                                let s_row = stream.clone_dtoh(
                                    &src_ls
                                        .compress_kv_s_gpu
                                        .slice(idx * n_blk..(idx + 1) * n_blk),
                                )?;
                                dequant_nvfp4_row(&q_row, &s_row, 1.0, &mut deq_tmp);
                                keys.extend_from_slice(&deq_tmp);
                            } else {
                                let row_bf16 = stream.clone_dtoh(
                                    &src_ls.compress_kv_gpu.slice(idx * hd..(idx + 1) * hd),
                                )?;
                                for b in row_bf16 {
                                    keys.push(bf16_bits_to_f32(b));
                                }
                            }
                            num_keys += 1;
                        }
                    }
                }
            }

            layer_contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys,
                head_dim: hd,
            });
        }
        let last_final_norm_hidden = if state.dfly2_last_final_norm_hidden.is_empty() {
            let raw = stream.clone_dtoh(&state.last_final_norm_gpu)?;
            bf16_bits_slice_to_f32(&raw)
        } else {
            state.dfly2_last_final_norm_hidden.clone()
        };
        Ok(Dsv41Dfly2TargetState {
            last_final_norm_hidden,
            layer_contexts,
        })
    }
}
