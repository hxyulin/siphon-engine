//! DeepSeek-V4.1 Apple Silicon Metal engine definition, initialization (from in-memory
//! [`Dsv41ModelWeights`] or zero-copy `mmap` streaming safetensors), RoPE tables, and accessors.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use siphon_kernels::{CanonicalBundleSpec, CanonicalMoeKind, canonical_bundle_spec_for_dsv41};

use super::dspark::Dsv41MetalDSpark;
use super::expert_lru::{
    DEFAULT_METAL_LRU_IO_WORKERS, MetalExpertLruPool, MetalExpertLruStats, MetalLayerExpertLru,
    host_expert_weight_bytes, plan_layer_slots,
};
use super::kernels::Dsv41MetalKernels;
use super::state::{Dsv41MetalState, MetalLayerKvState, MetalScratchArena, grow_cap_chunked};
use super::weights::{
    Dsv41MetalEmbedStore, Dsv41MetalMemStats, MemAccum, MetalAbsVqCodebooks, MetalHeadWeight,
    MetalLayerWeights, MetalShardPool, MetalSlice,
};
use super::{Dsv41MetalOptions, f32_slice_to_bf16_bits};
use crate::dosa_indexer::DosaIndexerConfig;
use crate::dosa_indexer::metal::MetalDosaIndexerKernels;
use crate::dsv41::cpu::precompute_rope_inv_freq;
use crate::dsv41::quant_manifest::Dsv41QuantManifest;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{
    Dsv41CaptureOpts, Dsv41Config, Dsv41EngramTable, Dsv41ExpertWeight, Dsv41ModelWeights,
    Dsv41MtpLayerWeights, Dsv41StageOutput, Dsv41StepOutput,
};
use crate::engram::{EngramDiskStore, NgramHashState, load_or_build_compressed_token_map};
use crate::metal::device::{MetalBuffer, MetalDevice};
use crate::prompt_lookup::PROMPT_LOOKUP_BURST_MAX_DRAFT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MetalForwardMode {
    HostFull,
    NoLogits,
    GpuArgmaxLast,
    GpuArgmaxAll,
    GpuLogitsLast,
    GpuLogitsAll,
}

pub(super) struct FastMetalStageResult {
    pub(super) output: Dsv41StageOutput,
    pub(super) argmax_tokens: Vec<u32>,
}

pub(super) enum MetalDsparkSource {
    InMemory(Vec<Dsv41MtpLayerWeights>),
    StreamingDir(PathBuf),
}

/// Lazily-grown Metal RoPE cos/sin table (`[cap, rope_dim / 2]` f32).
pub(super) struct MetalRopeTable {
    inv_freq: Vec<f32>,
    half_dim: usize,
    pub(super) len: usize,
    pub(super) cos: MetalBuffer,
    pub(super) sin: MetalBuffer,
}

impl MetalRopeTable {
    pub(super) fn new(
        dev: &MetalDevice,
        theta: f32,
        rope_dim: usize,
        yarn: Option<&crate::dsv41::Dsv41RopeScaling>,
        init_len: usize,
    ) -> Result<Self> {
        let inv_freq = match yarn {
            Some(rs) => precompute_rope_inv_freq(
                rope_dim,
                theta,
                rs.original_max_position_embeddings,
                rs.factor,
                rs.beta_fast,
                rs.beta_slow,
            ),
            None => precompute_rope_inv_freq(rope_dim, theta, 0, 1.0, 32.0, 1.0),
        };
        let half_dim = inv_freq.len();
        let mut tbl = Self {
            inv_freq,
            half_dim,
            len: 0,
            cos: dev.alloc_buffer(16)?,
            sin: dev.alloc_buffer(16)?,
        };
        tbl.ensure_len(dev, init_len.max(256))?;
        Ok(tbl)
    }

    pub(super) fn ensure_len(&mut self, dev: &MetalDevice, needed: usize) -> Result<()> {
        if needed <= self.len {
            return Ok(());
        }
        let next = grow_cap_chunked(self.len, needed);
        let mut cos_h = vec![0.0f32; next * self.half_dim];
        let mut sin_h = vec![0.0f32; next * self.half_dim];
        for pos in 0..next {
            let p = pos as f32;
            let row = pos * self.half_dim;
            for (j, &inv) in self.inv_freq.iter().enumerate() {
                let ang = p * inv;
                let (s, c) = ang.sin_cos();
                cos_h[row + j] = c;
                sin_h[row + j] = s;
            }
        }
        self.cos = dev.buffer_from_f32(&cos_h)?;
        self.sin = dev.buffer_from_f32(&sin_h)?;
        self.len = next;
        Ok(())
    }
}

/// Live Apple Silicon Metal engine for a full DeepSeek-V4.1 model or pipeline stage
/// `[stage_start..stage_end)`.
pub struct Dsv41MetalEngine {
    pub(super) dev: Arc<MetalDevice>,
    pub(super) kernels: Arc<Dsv41MetalKernels>,
    pub(super) config: Dsv41Config,
    pub(super) stage_start: usize,
    pub(super) stage_end: usize,
    pub(super) options: Dsv41MetalOptions,
    engram_cache_bytes: usize,
    pub(super) engram_token_map: Option<(Vec<i32>, usize)>,
    pub(super) dspark_source: Option<MetalDsparkSource>,
    pub(super) embed: Option<Dsv41MetalEmbedStore>,
    /// Declared BEFORE `layers` so worker threads shut down before any layer MetalBuffer drops.
    pub(super) _expert_lru_pool: Option<Arc<MetalExpertLruPool>>,
    pub(super) layers: Vec<MetalLayerWeights>,
    pub(super) final_norm: Option<MetalSlice>,
    pub(super) head: Option<MetalHeadWeight>,
    pub(super) ones_hc_dim: MetalBuffer,
    pub(super) absvq_cbs: MetalAbsVqCodebooks,
    pub(super) swa_rope: Mutex<MetalRopeTable>,
    pub(super) compress_rope: Mutex<MetalRopeTable>,
    pub(super) dosa_cfg: DosaIndexerConfig,
    pub(super) dosa_kernels: Mutex<Option<Arc<MetalDosaIndexerKernels>>>,
}

#[expect(
    clippy::fn_params_excessive_bools,
    reason = "mirrors the 4 orthogonal MoE expert families"
)]
fn build_bundle_spec(
    has_bf16: bool,
    has_absvq: bool,
    has_mxfp4: bool,
    has_nvfp4_pe: bool,
) -> CanonicalBundleSpec {
    let mut spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
    if has_bf16 && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
        spec.moe = CanonicalMoeKind::All;
    }
    spec
}

impl Dsv41MetalEngine {
    /// Builds a Metal engine from in-memory [`Dsv41ModelWeights`] with default options.
    pub fn new(weights: Arc<Dsv41ModelWeights>) -> Result<Self> {
        let opts = Dsv41MetalOptions::for_config(&weights.config);
        Self::from_weights(weights, opts)
    }

    /// Builds a Metal engine from in-memory [`Dsv41ModelWeights`] with explicit
    /// [`Dsv41MetalOptions`] (used for synthetic parity tests and in-memory checkpoints).
    #[expect(
        clippy::needless_pass_by_value,
        clippy::too_many_lines,
        reason = "uploads in-memory stage weights onto Metal with ergonomic Arc<Dsv41ModelWeights> signature"
    )]
    pub fn from_weights(
        weights: Arc<Dsv41ModelWeights>,
        options: Dsv41MetalOptions,
    ) -> Result<Self> {
        let dev = Arc::new(
            MetalDevice::system_default()
                .context("opening Apple Silicon Metal device for DeepSeek-V4.1")?,
        );
        let cfg = weights.config.clone();

        let mut has_bf16 = false;
        let mut has_absvq = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4_pe = false;
        let inspect =
            |ew: &Dsv41ExpertWeight, bf: &mut bool, av: &mut bool, mx: &mut bool, nv: &mut bool| {
                match ew {
                    Dsv41ExpertWeight::Bf16 { .. } => *bf = true,
                    Dsv41ExpertWeight::Mxfp4 { .. } => *mx = true,
                    Dsv41ExpertWeight::Nvfp4 { .. } => *nv = true,
                    _ => *av = true,
                }
            };
        for lw in &weights.layers {
            inspect(
                &lw.ffn.experts_w1,
                &mut has_bf16,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect(
                &lw.ffn.experts_w2,
                &mut has_bf16,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect(
                &lw.ffn.experts_w3,
                &mut has_bf16,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        if options.load_dspark {
            for mtp in &weights.mtp {
                inspect(
                    &mtp.ffn.experts_w1,
                    &mut has_bf16,
                    &mut has_absvq,
                    &mut has_mxfp4,
                    &mut has_nvfp4_pe,
                );
            }
        }
        let bundle_spec = build_bundle_spec(has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe);
        let kernels = Arc::new(Dsv41MetalKernels::compile(&dev, &bundle_spec)?);

        let embed = weights
            .embed
            .as_ref()
            .map(|w| Dsv41MetalEmbedStore::from_linear(&dev, w, options.host_embed))
            .transpose()?;
        let use_lru = options.expert_cache_bytes.is_some() || options.expert_cache_slots.is_some();
        let (expert_lru_pool, layer_slots): (Option<Arc<MetalExpertLruPool>>, Vec<usize>) =
            if use_lru {
                let pool = Arc::new(MetalExpertLruPool::new(DEFAULT_METAL_LRU_IO_WORKERS));
                let mut exp_bytes = Vec::with_capacity(weights.layers.len());
                let mut n_exps = Vec::with_capacity(weights.layers.len());
                let mut max_topk = 1usize;
                for lw in &weights.layers {
                    let (ne, tk) = cfg.moe_counts_for_layer(lw.layer_id);
                    max_topk = max_topk.max(tk);
                    n_exps.push(ne);
                    let per_exp = (host_expert_weight_bytes(&lw.ffn.experts_w1)
                        + host_expert_weight_bytes(&lw.ffn.experts_w2)
                        + host_expert_weight_bytes(&lw.ffn.experts_w3))
                        / ne.max(1);
                    exp_bytes.push(per_exp);
                }
                let slots = plan_layer_slots(
                    &exp_bytes,
                    &n_exps,
                    max_topk,
                    options.expert_cache_bytes,
                    options.expert_cache_slots,
                );
                (Some(pool), slots)
            } else {
                (None, Vec::new())
            };

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (i, lw) in weights.layers.iter().enumerate() {
            let lru_cfg = expert_lru_pool
                .as_ref()
                .map(|p| (Arc::clone(p), layer_slots[i], options.expert_cache_prefetch));
            layers.push(MetalLayerWeights::from_host(&dev, lw, &cfg, lru_cfg)?);
        }
        let final_norm = weights
            .norm
            .as_ref()
            .map(|n| MetalSlice::from_u16(&dev, &f32_slice_to_bf16_bits(n)))
            .transpose()?;
        let head = weights
            .head
            .as_ref()
            .map(|h| MetalHeadWeight::from_host(&dev, h, options.int8_lm_head))
            .transpose()?;

        let ones_bits = vec![bf16::from_f32(1.0).to_bits(); cfg.hc_mult * cfg.hidden_size];
        let ones_hc_dim = dev.buffer_from_bytes(super::u16_slice_as_bytes(&ones_bits))?;
        let absvq_cbs = MetalAbsVqCodebooks::new(&dev)?;
        let swa_rope = Mutex::new(MetalRopeTable::new(
            &dev,
            cfg.rope_theta,
            cfg.qk_rope_head_dim,
            None,
            512,
        )?);
        let yarn =
            (cfg.rope_scaling.original_max_position_embeddings > 0).then_some(&cfg.rope_scaling);
        let compress_rope = Mutex::new(MetalRopeTable::new(
            &dev,
            cfg.compress_rope_theta,
            cfg.qk_rope_head_dim,
            yarn,
            512,
        )?);
        let dspark_source = if options.load_dspark && !weights.mtp.is_empty() {
            Some(MetalDsparkSource::InMemory(weights.mtp.clone()))
        } else {
            None
        };

        Ok(Self {
            dev,
            kernels,
            config: cfg,
            stage_start: weights.stage_start,
            stage_end: weights.stage_end,
            options,
            engram_cache_bytes: 0,
            engram_token_map: weights.engram_token_map.clone(),
            dspark_source,
            embed,
            _expert_lru_pool: expert_lru_pool,
            layers,
            final_norm,
            head,
            ones_hc_dim,
            absvq_cbs,
            swa_rope,
            compress_rope,
            dosa_cfg: DosaIndexerConfig::from_env(),
            dosa_kernels: Mutex::new(None),
        })
    }

    /// Loads a DeepSeek-V4.1 checkpoint directory directly onto Apple Silicon Metal using
    /// zero-copy `mmap` (`newBufferWithBytesNoCopy`) for shard-aligned tensors (`T16`, `FP8`,
    /// `BF16`, `NVFP4`).
    #[expect(
        clippy::too_many_lines,
        reason = "streams safetensors shards into zero-copy Metal buffers, Engram store, and RoPE tables"
    )]
    pub fn load_dir_streaming_with_options(
        dir: &Path,
        stage_start: usize,
        stage_end: usize,
        engram_cache_bytes: usize,
        options: Dsv41MetalOptions,
    ) -> Result<Self> {
        let cfg = Dsv41Config::from_dir(dir)?;
        ensure!(
            stage_start < stage_end && stage_end <= cfg.num_hidden_layers,
            "invalid Metal stage range [{stage_start}..{stage_end}) for {} layers",
            cfg.num_hidden_layers
        );

        let dev = Arc::new(
            MetalDevice::system_default()
                .context("opening Apple Silicon Metal device for DeepSeek-V4.1")?,
        );
        let mut reader = SafetensorsShardIndex::open(dir)?;
        let manifest = Dsv41QuantManifest::load_optional(dir)?;
        let (has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe) =
            reader.detect_dsv41_moe_families(stage_start, stage_end, &cfg, manifest.as_ref());
        let bundle_spec = build_bundle_spec(has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe);
        let kernels = Arc::new(Dsv41MetalKernels::compile(&dev, &bundle_spec)?);

        let use_lru = (options.expert_cache_bytes.is_some()
            || options.expert_cache_slots.is_some())
            && manifest.is_some();
        // When Expert SLRU is active, do NOT mmap entire multi-GiB safetensors shards into
        // Metal's residency set just to slice the ~7.5 GiB of dense/attention weights — otherwise
        // the full 120–225 GiB shards get wired into MTLResidencySet on top of the SLRU slabs!
        let mut pool = MetalShardPool::new_for_dir(options.nocopy_mmap && !use_lru, dir);
        let is_first = stage_start == 0;
        let is_last = stage_end == cfg.num_hidden_layers;
        let has_dspark_weights = options.load_dspark
            && is_last
            && cfg.dspark_block_size > 0
            && cfg.num_nextn_predict_layers > 0
            && reader.contains("mtp.0.attn_norm.weight");

        // Open optional NVMe Engram disk store if this stage includes Engram layers.
        let stage_engram_layers: Vec<usize> = cfg
            .engram_layer_ids
            .iter()
            .copied()
            .filter(|&l| {
                l >= stage_start
                    && l < stage_end
                    && reader.contains(&format!("layers.{l}.engram.wkv.weight"))
            })
            .collect();
        let (engram_disk, engram_token_map) = if stage_engram_layers.is_empty() {
            (None, None)
        } else {
            let disk =
                EngramDiskStore::open_from_dir(dir, &stage_engram_layers, engram_cache_bytes)
                    .ok()
                    .map(Arc::new);
            let (map, csize) = load_or_build_compressed_token_map(dir)?;
            if cfg.engram_compressed_vocab_size > 0 {
                ensure!(
                    csize == cfg.engram_compressed_vocab_size,
                    "Engram compressed_vocab_size mismatch: built {csize} vs config.json {}",
                    cfg.engram_compressed_vocab_size
                );
            }
            (disk, Some((map, csize)))
        };

        let embed = if is_first || has_dspark_weights {
            Some(Dsv41MetalEmbedStore::from_reader(
                &dev,
                &mut pool,
                &mut reader,
                "embed",
                options.host_embed,
            )?)
        } else {
            None
        };

        let (expert_lru_pool, layer_slots): (Option<Arc<MetalExpertLruPool>>, Vec<usize>) =
            if use_lru {
                let lru_pool = Arc::new(MetalExpertLruPool::new(DEFAULT_METAL_LRU_IO_WORKERS));
                let mut exp_bytes = Vec::with_capacity(stage_end - stage_start);
                let mut n_exps = Vec::with_capacity(stage_end - stage_start);
                let mut max_topk = 1usize;
                for l in stage_start..stage_end {
                    let (ne, tk) = cfg.moe_counts_for_layer(l);
                    max_topk = max_topk.max(tk);
                    n_exps.push(ne);
                    let eb = manifest
                        .as_ref()
                        .and_then(|m| m.layers.get(&l))
                        .map(|spec| {
                            MetalLayerExpertLru::packed_expert_bytes(
                                &reader,
                                &format!("layers.{l}.ffn"),
                                ne,
                                spec,
                            )
                        })
                        .transpose()?
                        .unwrap_or(0);
                    exp_bytes.push(eb);
                }
                let slots = plan_layer_slots(
                    &exp_bytes,
                    &n_exps,
                    max_topk,
                    options.expert_cache_bytes,
                    options.expert_cache_slots,
                );
                (Some(lru_pool), slots)
            } else {
                (None, Vec::new())
            };

        let mut layers = Vec::with_capacity(stage_end - stage_start);
        for (i, l) in (stage_start..stage_end).enumerate() {
            let lru_cfg = expert_lru_pool
                .as_ref()
                .map(|p| (Arc::clone(p), layer_slots[i], options.expert_cache_prefetch));
            layers.push(MetalLayerWeights::from_reader(
                &dev,
                &mut pool,
                &mut reader,
                &cfg,
                l,
                manifest.as_ref(),
                engram_disk.as_ref(),
                &stage_engram_layers,
                lru_cfg,
            )?);
        }

        let (final_norm, head) = if is_last {
            let fn_w = pool.load_bf16_vec(&dev, &mut reader, "norm.weight")?;
            let h_w = MetalHeadWeight::from_reader(
                &dev,
                &mut pool,
                &mut reader,
                "head",
                options.int8_lm_head,
            )?;
            (Some(fn_w), Some(h_w))
        } else {
            (None, None)
        };

        let ones_bits = vec![bf16::from_f32(1.0).to_bits(); cfg.hc_mult * cfg.hidden_size];
        let ones_hc_dim = dev.buffer_from_bytes(super::u16_slice_as_bytes(&ones_bits))?;
        let absvq_cbs = MetalAbsVqCodebooks::new(&dev)?;
        let swa_rope = Mutex::new(MetalRopeTable::new(
            &dev,
            cfg.rope_theta,
            cfg.qk_rope_head_dim,
            None,
            1024,
        )?);
        let yarn =
            (cfg.rope_scaling.original_max_position_embeddings > 0).then_some(&cfg.rope_scaling);
        let compress_rope = Mutex::new(MetalRopeTable::new(
            &dev,
            cfg.compress_rope_theta,
            cfg.qk_rope_head_dim,
            yarn,
            1024,
        )?);

        let dspark_source =
            has_dspark_weights.then(|| MetalDsparkSource::StreamingDir(dir.to_path_buf()));

        Ok(Self {
            dev,
            kernels,
            config: cfg,
            stage_start,
            stage_end,
            options,
            engram_cache_bytes,
            engram_token_map,
            dspark_source,
            embed,
            _expert_lru_pool: expert_lru_pool,
            layers,
            final_norm,
            head,
            ones_hc_dim,
            absvq_cbs,
            swa_rope,
            compress_rope,
            dosa_cfg: DosaIndexerConfig::from_env(),
            dosa_kernels: Mutex::new(None),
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

    pub(super) fn get_or_compile_dosa_kernels(&self) -> Result<Arc<MetalDosaIndexerKernels>> {
        let mut guard = self.dosa_kernels.lock().expect("dosa_kernels mutex");
        if let Some(ref k) = *guard {
            return Ok(Arc::clone(k));
        }
        let compiled = Arc::new(MetalDosaIndexerKernels::compile(&self.dev)?);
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
    pub const fn options(&self) -> Dsv41MetalOptions {
        self.options
    }

    #[must_use]
    pub const fn has_dspark(&self) -> bool {
        self.dspark_source.is_some()
    }

    #[must_use]
    pub fn has_engram(&self) -> bool {
        self.layers.iter().any(|l| l.engram.is_some())
    }

    /// Returns `true` when any layer uses `S=12` Gaussian `T16` routed experts (`4`-load pair LUT
    /// on Apple Silicon, steeper per-token verify slope than `S=10` quad-LUT).
    #[must_use]
    pub fn has_t16_gauss_s12(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(
                l.ffn.experts_w1,
                super::weights::MetalExpertWeight::T16 { group_shift, .. }
                    if (group_shift & siphon_kernels::T16_GAUSS_S12_FLAG) != 0
            )
        })
    }

    #[must_use]
    pub fn device_name(&self) -> String {
        self.dev.name()
    }

    #[must_use]
    pub(crate) fn device(&self) -> &MetalDevice {
        &self.dev
    }

    #[must_use]
    pub fn is_metal4(&self) -> bool {
        self.kernels.is_metal4
    }

    /// Non-blocking lookahead warm-prefetch of recent active experts across front layers
    /// `0..max_layers` (overlapped with DSpark drafting on Metal SLRU runs; no-op when resident).
    pub(super) fn prefetch_front_expert_lrus(&self, max_layers: usize) {
        for lw in self.layers.iter().take(max_layers) {
            if let Some(ref lru) = lw.ffn.expert_lru {
                lru.prefetch_recent();
            }
        }
    }

    /// Aggregate Metal GPU Expert SLRU Cache telemetry across all cached layers (`None` when
    /// running 100% resident).
    #[must_use]
    pub fn expert_lru_stats(&self) -> Option<MetalExpertLruStats> {
        let mut agg = MetalExpertLruStats::default();
        let mut any = false;
        for lw in &self.layers {
            if let Some(ref lru) = lw.ffn.expert_lru {
                any = true;
                let s = lru.stats();
                agg.hits += s.hits;
                agg.misses += s.misses;
                agg.prefetch_hits += s.prefetch_hits;
                agg.prefetch_issued += s.prefetch_issued;
                agg.evictions += s.evictions;
                agg.bytes_read += s.bytes_read;
                agg.io_wait_ns += s.io_wait_ns;
                agg.total_slots += s.total_slots;
                agg.total_experts += s.total_experts;
                agg.wired_bytes += s.wired_bytes;
            }
        }
        any.then_some(agg)
    }

    /// Maximum safe token count per forward chunk when Metal GPU Expert SLRU Cache is active so
    /// `seq_len * top_k <= min_n_slots` guarantees zero slot exhaustion.
    #[must_use]
    pub(super) fn max_lru_chunk_tokens(&self) -> Option<usize> {
        let mut cap: Option<usize> = None;
        for lw in &self.layers {
            if let Some(ref lru) = lw.ffn.expert_lru {
                let (_, topk) = self.config.moe_counts_for_layer(lw.layer_id);
                let c = (lru.n_slots() / topk.max(1)).max(1);
                cap = Some(cap.map_or(c, |prev| prev.min(c)));
            }
        }
        cap
    }

    /// Returns exact unified-memory residency breakdown across backbone, drafter, KV, and scratch.
    #[must_use]
    pub fn mem_stats(
        &self,
        state: Option<&Dsv41MetalState>,
        dspark: Option<&Dsv41MetalDSpark>,
    ) -> Dsv41MetalMemStats {
        let mut acc = MemAccum::default();
        if let Some(ref e) = self.embed {
            acc.add(e.mem_accum());
        }
        for lw in &self.layers {
            acc.add(lw.mem_accum());
        }
        if let Some(ref fn_w) = self.final_norm {
            acc.add_slice(fn_w);
        }
        if let Some(ref h) = self.head {
            acc.add(h.mem_accum());
        }
        acc.copied += self.ones_hc_dim.len() as u64;

        let (host_embed_bytes, embed_mode) = match self.embed.as_ref() {
            Some(e) => (e.host_bytes(), e.mode_label()),
            None => (0, "none"),
        };
        let engram_lru_bytes = if self.layers.iter().any(|l| {
            matches!(
                l.engram.as_ref().map(|e| &e.table),
                Some(Dsv41EngramTable::Disk { .. })
            )
        }) {
            self.engram_cache_bytes as u64
        } else {
            0
        };

        Dsv41MetalMemStats {
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            gpu_weights_bytes: acc.copied,
            mmap_nocopy_bytes: acc.mmap,
            gpu_drafter_bytes: dspark.map_or(0, Dsv41MetalDSpark::gpu_bytes),
            kv_cache_bytes: state.map_or(0, Dsv41MetalState::kv_bytes),
            scratch_bytes: state.map_or(0, Dsv41MetalState::scratch_bytes),
            host_embed_bytes,
            embed_mode,
            engram_lru_bytes,
            working_set_limit_bytes: self.dev.recommended_working_set_bytes(),
        }
    }

    /// Allocates a fresh per-sequence [`Dsv41MetalState`] with persistent scratch arena.
    pub fn new_state(&self) -> Result<Dsv41MetalState> {
        self.new_state_with_scratch_cap(PROMPT_LOOKUP_BURST_MAX_DRAFT + 1)
    }

    pub(super) fn new_scratch_arena(&self, init_seq: usize) -> Result<MetalScratchArena> {
        let cfg = &self.config;
        let n_eng = self.layers.iter().filter(|l| l.engram.is_some()).count();
        let max_engram_in = if n_eng > 0 {
            cfg.engram_max_ngram_size.saturating_sub(1) * cfg.engram_n_heads * cfg.engram_head_dim
        } else {
            0
        };
        MetalScratchArena::new(&self.dev, cfg, max_engram_in, n_eng, init_seq)
    }

    pub(super) fn new_state_with_scratch_cap(&self, init_seq: usize) -> Result<Dsv41MetalState> {
        let cfg = &self.config;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut win_undo = Vec::with_capacity(self.layers.len());
        let mut win_undo_q = Vec::with_capacity(self.layers.len());
        let mut win_undo_s = Vec::with_capacity(self.layers.len());
        let mut comp_kv_undo = Vec::with_capacity(self.layers.len());
        let mut comp_score_undo = Vec::with_capacity(self.layers.len());
        let init_steps = init_seq.max(1);
        let init_undo = init_steps * cfg.head_dim * size_of::<u16>();
        let init_undo_q = init_steps * (cfg.head_dim / 2);
        let init_undo_s = init_steps * (cfg.head_dim / 16);
        let init_comp_undo = init_steps * cfg.head_dim * size_of::<f32>();
        for lw in &self.layers {
            let ratio = cfg.compress_ratio(lw.layer_id);
            let use_swa_nvfp4 = self.options.kv_nvfp4 && ratio > 0;
            layers.push(MetalLayerKvState::new(
                &self.dev,
                cfg,
                lw.layer_id,
                self.options.kv_nvfp4,
                self.options.index_k_i8,
            )?);
            if use_swa_nvfp4 {
                win_undo.push(self.dev.alloc_buffer(16)?);
                win_undo_q.push(self.dev.alloc_buffer(init_undo_q)?);
                win_undo_s.push(self.dev.alloc_buffer(init_undo_s)?);
            } else {
                win_undo.push(self.dev.alloc_buffer(init_undo)?);
                win_undo_q.push(self.dev.alloc_buffer(16)?);
                win_undo_s.push(self.dev.alloc_buffer(16)?);
            }
            if cfg.is_kv_source(lw.layer_id) && ratio > 1 {
                comp_kv_undo.push(Some(self.dev.alloc_buffer(init_comp_undo)?));
                comp_score_undo.push(Some(self.dev.alloc_buffer(init_comp_undo)?));
            } else {
                comp_kv_undo.push(None);
                comp_score_undo.push(None);
            }
        }

        let n_eng = self.layers.iter().filter(|l| l.engram.is_some()).count();
        let scratch = Box::new(self.new_scratch_arena(init_seq)?);
        let engram_hash = if n_eng > 0 {
            if let Some(layout) = cfg.engram_layout()? {
                let (tmap, csize) = self.engram_token_map.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Engram layers present but engram_token_map missing")
                })?;
                Some(NgramHashState::new(
                    layout,
                    tmap.clone(),
                    *csize,
                    cfg.engram_pad_token_id,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let dspark_tap_bytes =
            (cfg.dspark_target_layer_ids.len() * cfg.hidden_size).max(1) * size_of::<u16>();

        Ok(Dsv41MetalState {
            seq_len: 0,
            stage_start: self.stage_start,
            stage_end: self.stage_end,
            layers,
            scratch,
            win_undo,
            win_undo_q,
            win_undo_s,
            comp_kv_undo,
            comp_score_undo,
            engram_hash,
            last_dspark_tap: self.dev.alloc_buffer(dspark_tap_bytes)?,
            last_snapshot: None,
        })
    }

    /// Full-model forward convenience wrapper on Apple Silicon Metal (`stage_start == 0`,
    /// `stage_end == num_hidden_layers`).
    pub fn forward_tokens_metal(
        &self,
        state: &mut Dsv41MetalState,
        tokens: &[u32],
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        ensure!(
            self.stage_start == 0 && self.stage_end == self.config.num_hidden_layers,
            "forward_tokens_metal requires a full single-stage engine (got [{}..{}))",
            self.stage_start,
            self.stage_end
        );
        self.forward_stage_metal(state, Some(tokens), None, start_pos, capture)
    }
}
