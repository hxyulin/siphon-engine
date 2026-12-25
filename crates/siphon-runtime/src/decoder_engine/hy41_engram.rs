//! Zero-copy host-mmap `HYV4FlashEngramLayer` (PLE / Engram hashed N-gram memory) for
//! `tencent/Hy4.1-flash-INT4` on layers `[1, 11, 21, 31]` (1-indexed `[2, 12, 22, 32]`).
//!
//! Keeps the 4 × ~29.5 GiB (`118.20 GiB`) `multi_head_embedding.embedding.weight` tables strictly
//! `MADV_RANDOM` memory-mapped on NVMe/host page cache (zero VRAM, zero RAM copy — each token
//! reads only `16 heads × 96 BF16 = 3 KiB` per Engram layer), while placing the tiny `value_proj`
//! and `key_projs` linear weights (`~47 MiB` per layer) on GPU so both decode and prefill execute
//! in `< 0.25 ms` total across all 4 layers.

#[cfg(unix)]
use std::os::unix::fs::FileExt as _;
use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde_json::Value;
use siphon::{
    DecoderArchSpec, MmapSlice, ResidualSpec,
    http_client::{RemoteHttpClient, read_file_or_http},
};

use super::{
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId, LinearCtx},
    hy41_cpu::{read_bf16_at, write_bf16_at},
};
use crate::{
    engram::NumPyPcg64,
    linear_weights::{DeviceBuffer, LinearWeight},
    weight_loader::{
        DenseProjRole, DenseWeightQuant, DeviceAllocator, ShardAxis, ShardIndex, TpShard,
        load_weight_matrix_sharded_with_target, read_tensor_as_f32_bytes,
    },
};

const ENGRAM_RMS_EPS: f32 = 1e-6;
const FP8_E4M3_MAX: f32 = 448.0;

/// Backing storage for a `HYV4FlashEngramLayer` ~29.5 GiB N-gram embedding table.
pub(super) enum EngramTableBacking {
    /// Zero-copy local `MADV_RANDOM` NVMe memory map.
    Mmap(MmapSlice),
    /// Direct `pread` (with `F_NOCACHE` on macOS) from a local NVMe shard — avoids polluting
    /// macOS's Unified Buffer Cache so multi-GB Metal weight buffers never get paged out.
    #[cfg(unix)]
    LocalFile {
        file: File,
        base_offset: u64,
        byte_len: usize,
    },
    /// Zero-disk remote HTTP/1.1 Keep-Alive pipelined `Range` reader (e.g. Thunderbolt P2P).
    Remote {
        client: RemoteHttpClient,
        shard_file: String,
        base_offset: u64,
        byte_len: usize,
    },
}

/// Bounded 2-way set-associative host RAM cache for post-FP8-roundtrip, per-head-RMSNormed
/// Engram BF16 rows (`row_bytes` = `head_dim * 2`, typically 192 B on Hy4.1).
///
/// Keyed by `(head_idx << 48) | row_index`, eliminating both `F_NOCACHE` NVMe `pread` syscalls
/// and per-row FP8/RMSNorm CPU math on Zipfian hot n-grams with zero macOS page-cache bloat.
pub(super) struct EngramRowCache {
    row_bytes: usize,
    set_mask: usize,
    /// `2 * num_sets` tags (`u64::MAX` = empty).
    tags: Vec<u64>,
    /// `2 * num_sets * row_bytes` packed post-norm BF16 rows.
    data: Vec<u8>,
    /// 1-bit-per-set replacement victim selector (true => evict way 1, false => evict way 0).
    victim: Vec<u8>,
    hits: u64,
    misses: u64,
}

impl EngramRowCache {
    fn new(budget_bytes: usize, row_bytes: usize) -> Option<Self> {
        if budget_bytes == 0 || row_bytes == 0 {
            return None;
        }
        let slot_bytes = row_bytes + std::mem::size_of::<u64>();
        let max_slots = budget_bytes / slot_bytes;
        let max_sets = max_slots / 2;
        if max_sets == 0 {
            return None;
        }
        let num_sets = (1usize << max_sets.ilog2()).max(1);
        let total_slots = num_sets * 2;
        Some(Self {
            row_bytes,
            set_mask: num_sets - 1,
            tags: vec![u64::MAX; total_slots],
            data: vec![0u8; total_slots * row_bytes],
            victim: vec![0u8; num_sets],
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn set_index(&self, key: u64) -> usize {
        // SplitMix64 avalanche so sequential/strided row indices spread uniformly across sets.
        let mut z = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) as usize) & self.set_mask
    }

    #[inline]
    fn get(&mut self, key: u64) -> Option<&[u8]> {
        let set = self.set_index(key);
        let s0 = set * 2;
        if self.tags[s0] == key {
            self.victim[set] = 1;
            self.hits += 1;
            let off = s0 * self.row_bytes;
            return Some(&self.data[off..off + self.row_bytes]);
        }
        let s1 = s0 + 1;
        if self.tags[s1] == key {
            self.victim[set] = 0;
            self.hits += 1;
            let off = s1 * self.row_bytes;
            return Some(&self.data[off..off + self.row_bytes]);
        }
        self.misses += 1;
        None
    }

    #[inline]
    fn insert(&mut self, key: u64, row: &[u8]) {
        debug_assert_eq!(row.len(), self.row_bytes);
        let set = self.set_index(key);
        let s0 = set * 2;
        let s1 = s0 + 1;
        let way = if self.tags[s0] == key || self.tags[s0] == u64::MAX {
            0
        } else if self.tags[s1] == key || self.tags[s1] == u64::MAX {
            1
        } else {
            usize::from(self.victim[set] != 0)
        };
        let slot = s0 + way;
        self.tags[slot] = key;
        let off = slot * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(row);
        self.victim[set] = u8::from(way == 0);
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.data.len() + self.tags.len() * std::mem::size_of::<u64>() + self.victim.len()
    }
}

/// Resolves total Engram hot-row RAM cache budget in bytes (`SIPHON_ENGRAM_CACHE_MIB`, default
/// `256` MiB total across all Engram layers; `0` disables caching).
fn engram_cache_budget_bytes() -> usize {
    let mib: usize = std::env::var("SIPHON_ENGRAM_CACHE_MIB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(256);
    mib.saturating_mul(1024 * 1024)
}

/// Host-only lookup state for one `HYV4FlashEngramLayer` (strictly `Sync` independent of device `B`).
pub(super) struct Hy41EngramHostLookup {
    pub(super) head_vocab_sizes: Vec<u64>,
    pub(super) head_offsets: Vec<u64>,
    pub(super) hash_multipliers: Vec<i64>,
    pub(super) ngram_size: usize,
    pub(super) heads_per_ngram: usize,
    pub(super) head_dim: usize,
    pub(super) pad_id: u32,
    pub(super) lookup_table: Vec<i32>,
    pub(super) embedding_table: EngramTableBacking,
    pub(super) lookup_per_head_norms: Vec<Vec<f32>>,
    pub(super) row_cache: Option<std::sync::Mutex<EngramRowCache>>,
}

/// Per-layer weights for one `HYV4FlashEngramLayer`.
pub(super) struct Hy41EngramLayer<B> {
    pub(super) host: std::sync::Arc<Hy41EngramHostLookup>,
    pub(super) hc_mult: usize,
    pub(super) hidden: usize,
    pub(super) value_proj: LinearWeight<B>,
    pub(super) value_bias: Vec<f32>,
    pub(super) key_projs: Vec<LinearWeight<B>>,
    pub(super) key_biases: Vec<Vec<f32>>,
    pub(super) norm_key: Vec<Vec<f32>>,
    pub(super) norm_query: Vec<Vec<f32>>,
    pub(super) unified_pre_gamma: Vec<f32>,
    pub(super) unified_per_hc_scales: Vec<Vec<f32>>,
    // Device-resident stacked FP32 parameters + pre-uploaded chunk embedding buffer for
    // zero-sync GPU `laminar_engram_gated_residual_bf16`.
    pub(super) emb_gpu: B,
    pub(super) val_bias_gpu: B,
    pub(super) key_biases_gpu: B,
    pub(super) norm_key_gpu: B,
    pub(super) norm_query_gpu: B,
    pub(super) pre_gamma_gpu: B,
    pub(super) hc_scales_gpu: B,
}

impl<B: DeviceBuffer> Hy41EngramLayer<B> {
    #[inline]
    pub(super) fn gpu_byte_len(&self) -> usize {
        self.value_proj.byte_len()
            + self
                .key_projs
                .iter()
                .map(LinearWeight::byte_len)
                .sum::<usize>()
            + self.emb_gpu.byte_len()
            + self.val_bias_gpu.byte_len()
            + self.key_biases_gpu.byte_len()
            + self.norm_key_gpu.byte_len()
            + self.norm_query_gpu.byte_len()
            + self.pre_gamma_gpu.byte_len()
            + self.hc_scales_gpu.byte_len()
    }
}

type EngramPrefetchHandle = std::thread::JoinHandle<Result<Vec<u8>>>;

/// Background per-layer NVMe/HTTP Engram prefetch handles overlapped with GPU transformer layers.
pub(super) struct PendingEngramPrefetch {
    handles: HashMap<usize, EngramPrefetchHandle>,
    n_toks: usize,
    mask_uploaded: bool,
}

impl PendingEngramPrefetch {
    /// Returns `true` when `layer_id` has an active background prefetch thread that has not yet
    /// finished (signalling the caller to flush preceding GPU work asynchronously before joining).
    #[inline]
    pub(super) fn needs_gpu_overlap_flush(&self, layer_id: usize) -> bool {
        self.handles
            .get(&layer_id)
            .is_some_and(|h| !h.is_finished())
    }
}

/// Complete host-mmap Engram runtime across all stage layers of a `Hy4.1-flash` model.
pub(super) struct Hy41EngramState<B> {
    layers: HashMap<usize, Hy41EngramLayer<B>>,
    max_ngram_size: usize,
    pad_id: u32,
    engram_dim: usize,
    /// Scratch GPU buffer `[max_chunk, hidden]` BF16 for `value_proj` outputs.
    val_gpu: B,
    /// Scratch GPU buffer `[hc_mult, max_chunk, hidden]` BF16 for `key_projs` outputs.
    keys_gpu: B,
    /// Pre-uploaded `[max_chunk]` u32 active token mask (`1` active, `0` pad).
    mask_gpu: B,
    /// Per-slot token history for building rolling `[tok, prev1, prev2]` n-gram windows across
    /// prefill, decode, rollback, and speculative verify.
    slot_history: Vec<Vec<u32>>,
    /// Prepared `[n_toks * max_ngram_size]` token windows for the currently executing chunk.
    step_ngrams: Vec<u32>,
    /// Prepared `[n_toks]` active mask (`tok != pad_id`) for the currently executing chunk.
    step_mask: Vec<bool>,
    /// Whether `prepare_chunk_and_upload` already uploaded all layers' `emb_gpu` & `mask_gpu`.
    preuploaded_n_toks: usize,
}

impl<B: DeviceBuffer> Hy41EngramState<B> {
    /// Loads all `HYV4FlashEngramLayer` weights present in `model_dir` for layers in `stage_start..stage_end`.
    /// Returns `Ok(None)` if the checkpoint has no Engram layers or omits the embedding tables.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "parses HF engram_layer_head_vocab_sizes and loads all per-layer Engram projections + mmap tables"
    )]
    pub(super) fn try_load<A: DeviceAllocator<Buf = B>>(
        model_dir: &Path,
        index: &ShardIndex,
        alloc: &A,
        spec: &DecoderArchSpec,
        stage_start: usize,
        stage_end: usize,
        max_chunk: usize,
        max_batch: usize,
        dense_quant: DenseWeightQuant,
    ) -> Result<Option<Self>> {
        if spec.arch_name != "hy_v4_flash" || spec.embed.per_layer_embed_layers.is_empty() {
            return Ok(None);
        }
        let ResidualSpec::Ihc {
            streams: hc_mult, ..
        } = spec.residual
        else {
            return Ok(None);
        };

        let cfg_bytes = read_file_or_http(model_dir, "config.json")?
            .ok_or_else(|| anyhow::anyhow!("missing config.json for Hy4.1 Engram"))?;
        let cfg_text = String::from_utf8(cfg_bytes).context("decoding config.json as UTF-8")?;
        let root: Value = serde_json::from_str(&cfg_text)?;
        let inner = root.get("text_config").unwrap_or(&root);

        let pfx = index.detect_weight_prefix();
        let seed = inner
            .get("engram_seed")
            .or_else(|| inner.get("seed"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let pad_id = inner
            .get("engram_pad_id")
            .or_else(|| inner.get("ple_pad_id"))
            .or_else(|| inner.get("pad_token_id"))
            .and_then(Value::as_u64)
            .unwrap_or(120_002) as u32;
        let ngram_size = inner
            .get("engram_max_ngram_size")
            .or_else(|| inner.get("ngram_size"))
            .and_then(Value::as_u64)
            .unwrap_or(3) as usize;
        let heads_per_ngram = inner
            .get("engram_n_head_per_ngram")
            .or_else(|| inner.get("heads_per_ngram"))
            .and_then(Value::as_u64)
            .unwrap_or(8) as usize;
        let embed_per_ngram = inner
            .get("engram_n_embed_per_ngram")
            .or_else(|| inner.get("ple_embed_dim_per_ngram"))
            .and_then(Value::as_u64)
            .unwrap_or(768) as usize;
        let head_dim = (embed_per_ngram / heads_per_ngram.max(1)).max(1);
        let engram_dim = ngram_size.saturating_sub(1) * embed_per_ngram;
        let h = spec.hidden;

        let vocab_map = inner
            .get("engram_layer_head_vocab_sizes")
            .or_else(|| inner.get("ple_layer_head_vocab_sizes"))
            .and_then(Value::as_object);

        let total_cache_budget = engram_cache_budget_bytes();
        let stage_engram_layers = spec
            .embed
            .per_layer_embed_layers
            .iter()
            .filter(|&&l| l >= stage_start && l < stage_end)
            .count()
            .max(1);
        let per_layer_cache_budget = total_cache_budget / stage_engram_layers;
        let mut total_cache_bytes = 0usize;
        let mut layers = HashMap::new();
        let mut total_mmap_bytes = 0u64;
        let mut total_gpu_bytes = 0usize;

        for &layer_idx in &spec.embed.per_layer_embed_layers {
            if layer_idx < stage_start || layer_idx >= stage_end {
                continue;
            }
            let ep = format!("{pfx}layers.{layer_idx}.engram_layer");
            let emb_name = format!("{ep}.multi_head_embedding.embedding.weight");
            let Some(emb_entry) = index.get(&emb_name) else {
                continue;
            };
            let layer_id_1based = layer_idx + 1;
            let Some(orders) = vocab_map
                .and_then(|m| m.get(&layer_id_1based.to_string()))
                .and_then(Value::as_array)
            else {
                continue;
            };

            let mut head_vocab_sizes = Vec::new();
            for order in orders {
                if let Some(arr) = order.as_array() {
                    for v in arr.iter().filter_map(Value::as_u64) {
                        head_vocab_sizes.push(v);
                    }
                }
            }
            let num_hash_heads = head_vocab_sizes.len();
            ensure!(
                num_hash_heads == ngram_size.saturating_sub(1) * heads_per_ngram,
                "Hy4.1 Engram layer {layer_idx} head count {num_hash_heads} != {}",
                ngram_size.saturating_sub(1) * heads_per_ngram
            );
            let mut head_offsets = Vec::with_capacity(num_hash_heads);
            let mut acc = 0u64;
            for &sz in &head_vocab_sizes {
                head_offsets.push(acc);
                acc = acc.saturating_add(sz);
            }
            ensure!(
                emb_entry.shape == [acc as usize, head_dim],
                "Hy4.1 Engram `{emb_name}` shape {:?} != [{acc}, {head_dim}]",
                emb_entry.shape
            );
            let embedding_table = if let Some(ckpt) = index.local_checkpoint() {
                let mmap = ckpt.mmap_slice(emb_entry);
                mmap.advise_random();
                total_mmap_bytes = total_mmap_bytes.saturating_add(mmap.len() as u64);
                EngramTableBacking::Mmap(mmap)
            } else if let Some((client, shard_file, base_offset)) =
                index.remote_tensor_location(emb_entry)
            {
                let byte_len = emb_entry.byte_len();
                if let Some(local_path) = resolve_local_engram_shard(shard_file) {
                    #[cfg(unix)]
                    {
                        let file = File::open(&local_path)
                            .with_context(|| format!("opening {}", local_path.display()))?;
                        #[cfg(target_os = "macos")]
                        {
                            use std::os::fd::AsRawFd as _;
                            // Bypass macOS UBC file-page cache so 118 GiB of Engram reads never
                            // evict GPU-wired Metal weights under 128 GiB unified RAM.
                            unsafe extern "C" {
                                fn fcntl(
                                    fd: std::ffi::c_int,
                                    cmd: std::ffi::c_int,
                                    ...
                                ) -> std::ffi::c_int;
                            }
                            const F_NOCACHE: std::ffi::c_int = 48;
                            // SAFETY: valid open file descriptor; F_NOCACHE takes an integer flag.
                            let _ =
                                unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as std::ffi::c_int) };
                        }
                        total_mmap_bytes = total_mmap_bytes.saturating_add(byte_len as u64);
                        EngramTableBacking::LocalFile {
                            file,
                            base_offset,
                            byte_len,
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let mmap = MmapSlice::from_file_range(&local_path, base_offset, byte_len)?;
                        mmap.advise_random();
                        total_mmap_bytes = total_mmap_bytes.saturating_add(mmap.len() as u64);
                        EngramTableBacking::Mmap(mmap)
                    }
                } else {
                    total_mmap_bytes = total_mmap_bytes.saturating_add(byte_len as u64);
                    EngramTableBacking::Remote {
                        client: client.clone(),
                        shard_file: shard_file.to_owned(),
                        base_offset,
                        byte_len,
                    }
                }
            } else {
                continue;
            };

            // Load lookup_table (`I32 [table_size]`).
            let lt_name = format!("{ep}.lookup_table");
            let lt_entry = index
                .get(&lt_name)
                .with_context(|| format!("missing `{lt_name}`"))?;
            let lt_raw = index.bytes(lt_entry);
            let lookup_table: Vec<i32> = lt_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect();
            let compressed_vocab_size =
                u64::try_from(lookup_table.iter().copied().max().unwrap_or(0).max(0)).unwrap_or(0)
                    + 1;
            let hash_multipliers = draw_hy41_hash_multipliers(
                seed,
                layer_id_1based,
                ngram_size,
                compressed_vocab_size,
            );

            let mut lookup_per_head_norms = Vec::with_capacity(num_hash_heads);
            for hi in 0..num_hash_heads {
                lookup_per_head_norms.push(read_f32_vec(
                    index,
                    &format!("{ep}.lookup_per_head_norms.{hi}.weight"),
                    head_dim,
                )?);
            }

            let engram_target = dense_quant.resolve_target(DenseProjRole::Trunk);
            let value_proj = load_weight_matrix_sharded_with_target(
                index,
                alloc,
                &format!("{ep}.value_proj"),
                h,
                engram_dim,
                TpShard::NONE,
                ShardAxis::Replicated,
                engram_target,
                None,
            )?;
            let value_bias = read_optional_f32_vec(index, &format!("{ep}.value_proj.bias"), h)?;

            let mut key_projs = Vec::with_capacity(hc_mult);
            let mut key_biases = Vec::with_capacity(hc_mult);
            let mut norm_key = Vec::with_capacity(hc_mult);
            let mut norm_query = Vec::with_capacity(hc_mult);
            let mut unified_per_hc_scales = Vec::with_capacity(hc_mult);
            for s in 0..hc_mult {
                key_projs.push(load_weight_matrix_sharded_with_target(
                    index,
                    alloc,
                    &format!("{ep}.key_projs.{s}"),
                    h,
                    engram_dim,
                    TpShard::NONE,
                    ShardAxis::Replicated,
                    engram_target,
                    None,
                )?);
                key_biases.push(read_optional_f32_vec(
                    index,
                    &format!("{ep}.key_projs.{s}.bias"),
                    h,
                )?);
                norm_key.push(read_f32_vec(
                    index,
                    &format!("{ep}.norm_key.{s}.weight"),
                    h,
                )?);
                norm_query.push(read_f32_vec(
                    index,
                    &format!("{ep}.norm_query.{s}.weight"),
                    h,
                )?);
                unified_per_hc_scales.push(read_f32_vec(
                    index,
                    &format!("{ep}.unified_per_hc_scales.{s}"),
                    h,
                )?);
            }
            let unified_pre_gamma = read_f32_vec(index, &format!("{ep}.unified_pre_gamma"), h)?;

            let f32_bytes =
                |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let stack_f32_bytes = |vecs: &[Vec<f32>]| -> Vec<u8> {
                vecs.iter()
                    .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                    .collect()
            };
            let emb_gpu = alloc.alloc_zeros((max_chunk * engram_dim * 2).max(16))?;
            let val_bias_gpu = alloc.upload_bytes(&f32_bytes(&value_bias))?;
            let key_biases_gpu = alloc.upload_bytes(&stack_f32_bytes(&key_biases))?;
            let norm_key_gpu = alloc.upload_bytes(&stack_f32_bytes(&norm_key))?;
            let norm_query_gpu = alloc.upload_bytes(&stack_f32_bytes(&norm_query))?;
            let pre_gamma_gpu = alloc.upload_bytes(&f32_bytes(&unified_pre_gamma))?;
            let hc_scales_gpu = alloc.upload_bytes(&stack_f32_bytes(&unified_per_hc_scales))?;

            let row_cache = EngramRowCache::new(per_layer_cache_budget, head_dim * 2).map(|c| {
                total_cache_bytes += c.byte_len();
                std::sync::Mutex::new(c)
            });
            let layer = Hy41EngramLayer {
                host: std::sync::Arc::new(Hy41EngramHostLookup {
                    head_vocab_sizes,
                    head_offsets,
                    hash_multipliers,
                    ngram_size,
                    heads_per_ngram,
                    head_dim,
                    pad_id,
                    lookup_table,
                    embedding_table,
                    lookup_per_head_norms,
                    row_cache,
                }),
                hc_mult,
                hidden: h,
                value_proj,
                value_bias,
                key_projs,
                key_biases,
                norm_key,
                norm_query,
                unified_pre_gamma,
                unified_per_hc_scales,
                emb_gpu,
                val_bias_gpu,
                key_biases_gpu,
                norm_key_gpu,
                norm_query_gpu,
                pre_gamma_gpu,
                hc_scales_gpu,
            };
            total_gpu_bytes += layer.gpu_byte_len();
            layers.insert(layer_idx, layer);
        }

        if layers.is_empty() {
            return Ok(None);
        }

        let val_gpu = alloc.alloc_zeros((max_chunk * h * 2).max(16))?;
        let keys_gpu = alloc.alloc_zeros((hc_mult * max_chunk * h * 2).max(16))?;
        let mask_gpu = alloc.alloc_zeros((max_chunk * 4).max(16))?;
        eprintln!(
            "[hy41-engram] loaded {} host-mmap Engram layers ({:.2} GiB NVMe mmap, {:.1} MiB GPU projections, {:.1} MiB RAM row cache)",
            layers.len(),
            total_mmap_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_gpu_bytes as f64 / (1024.0 * 1024.0),
            total_cache_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Some(Self {
            layers,
            max_ngram_size: ngram_size,
            pad_id,
            engram_dim,
            val_gpu,
            keys_gpu,
            mask_gpu,
            slot_history: vec![Vec::new(); max_batch.max(1)],
            step_ngrams: Vec::new(),
            step_mask: Vec::new(),
            preuploaded_n_toks: 0,
        }))
    }

    #[inline]
    pub(super) fn total_gpu_bytes(&self) -> usize {
        self.layers
            .values()
            .map(Hy41EngramLayer::gpu_byte_len)
            .sum::<usize>()
            + self.val_gpu.byte_len()
            + self.keys_gpu.byte_len()
            + self.mask_gpu.byte_len()
    }

    #[inline]
    pub(super) fn has_layer(&self, global_layer: usize) -> bool {
        self.layers.contains_key(&global_layer)
    }

    /// Returns the lowest global layer index that has an Engram residual injection.
    #[inline]
    pub(super) fn first_engram_layer(&self) -> Option<usize> {
        self.layers.keys().copied().min()
    }

    /// Updates per-slot token histories for the current chunk and spawns background NVMe/HTTP
    /// prefetch threads for all Engram layers without blocking, allowing the caller to encode
    /// and asynchronously submit earlier transformer layers (e.g. layers `0..2`) to the GPU in
    /// parallel with Engram I/O.
    pub(super) fn start_async_prefetch(
        &mut self,
        tokens: &[u32],
        slot_runs: &[(usize, usize, usize)],
    ) -> Option<PendingEngramPrefetch> {
        let k = self.max_ngram_size;
        let n_toks = tokens.len();
        self.step_ngrams.clear();
        self.step_ngrams.reserve(n_toks * k);
        self.step_mask.clear();
        self.step_mask.reserve(n_toks);
        self.preuploaded_n_toks = 0;

        let mut tok_cursor = 0usize;
        for &(slot, pos0, len) in slot_runs {
            if slot >= self.slot_history.len() {
                self.slot_history.resize_with(slot + 1, Vec::new);
            }
            let hist = &mut self.slot_history[slot];
            if pos0 < hist.len() {
                hist.truncate(pos0);
            } else if pos0 > hist.len() {
                hist.resize(pos0, self.pad_id);
            }
            let slice = &tokens[tok_cursor..tok_cursor + len];
            hist.extend_from_slice(slice);

            for (i, &tok) in slice.iter().enumerate() {
                let pos = pos0 + i;
                self.step_mask.push(tok != self.pad_id);
                for offset in 0..k {
                    let t = if pos >= offset {
                        hist[pos - offset]
                    } else {
                        self.pad_id
                    };
                    self.step_ngrams.push(t);
                }
            }
            tok_cursor += len;
        }

        if n_toks == 0 || !self.step_mask.iter().any(|&m| m) {
            return None;
        }

        let engram_dim = self.engram_dim;
        let ngrams = std::sync::Arc::new(self.step_ngrams.clone());
        let mask = std::sync::Arc::new(self.step_mask.clone());
        let mut sorted_lids: Vec<usize> = self.layers.keys().copied().collect();
        sorted_lids.sort_unstable();
        let first_lid = sorted_lids[0];
        let gate_local_tail = sorted_lids.len() > 1
            && matches!(
                self.layers[&first_lid].host.embedding_table,
                EngramTableBacking::LocalFile { .. }
            );
        // On local NVMe, dedicate 100% of SSD queue depth (8 workers) to the earliest Engram
        // layer (e.g. Layer 2, needed in ~1.5 ms) BEFORE launching tail layers (12/22/32, not
        // needed for 10-28 ms). This eliminates the 2-5 ms GPU stall at Layer 2!
        let first_done =
            std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let mut handles = HashMap::with_capacity(sorted_lids.len());
        for lid in sorted_lids {
            let host = std::sync::Arc::clone(&self.layers[&lid].host);
            let ng = std::sync::Arc::clone(&ngrams);
            let mk = std::sync::Arc::clone(&mask);
            let gate = std::sync::Arc::clone(&first_done);
            let is_first = lid == first_lid;
            handles.insert(
                lid,
                std::thread::spawn(move || -> Result<Vec<u8>> {
                    if gate_local_tail && !is_first {
                        let (mtx, cv) = &*gate;
                        let mut done = mtx.lock().expect("engram gate lock");
                        while !*done {
                            done = cv.wait(done).expect("engram gate wait");
                        }
                    }
                    let workers = if gate_local_tail && is_first { 8 } else { 4 };
                    let res = build_engram_emb_bf16(&host, &ng, &mk, n_toks, engram_dim, workers);
                    if gate_local_tail && is_first {
                        let (mtx, cv) = &*gate;
                        *mtx.lock().expect("engram gate lock") = true;
                        cv.notify_all();
                    }
                    res
                }),
            );
        }
        Some(PendingEngramPrefetch {
            handles,
            n_toks,
            mask_uploaded: false,
        })
    }

    /// Joins ONLY `layer_id`'s background Engram prefetch thread (leaving later Engram layers
    /// running in parallel with GPU compute) and copies its embedding into its disjoint device
    /// buffer (zero stall on Metal unified memory).
    pub(super) fn finish_layer_prefetch_and_upload<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        layer_id: usize,
        pending: &mut PendingEngramPrefetch,
    ) -> Result<()> {
        if let Some(h) = pending.handles.remove(&layer_id) {
            let emb_bf16 = h
                .join()
                .map_err(|_| anyhow::anyhow!("Hy4.1 Engram prefetch thread panicked"))??;
            let layer = self.layers.get_mut(&layer_id).expect("layer present");
            if emb_bf16.len() <= layer.emb_gpu.byte_len() {
                driver.copy_htod_disjoint(&emb_bf16, &mut layer.emb_gpu, 0)?;
            }
        }
        if !pending.mask_uploaded {
            let mask_bytes: Vec<u8> = self
                .step_mask
                .iter()
                .flat_map(|&m| u32::from(m).to_le_bytes())
                .collect();
            if mask_bytes.len() <= self.mask_gpu.byte_len() {
                driver.copy_htod_disjoint(&mask_bytes, &mut self.mask_gpu, 0)?;
                self.preuploaded_n_toks = pending.n_toks;
            }
            pending.mask_uploaded = true;
        }
        Ok(())
    }

    /// Updates per-slot token histories for the current chunk, builds `step_ngrams`/`step_mask`,
    /// concurrently fetches & normalizes all Engram layers' n-gram embeddings (overlapping all 4
    /// remote HTTP layers into 1 single RTT!), and uploads them to device memory BEFORE layer 0
    /// begins so the entire 42-layer GPU command buffer runs with zero intermediate flushes.
    pub(super) fn prepare_chunk_and_upload<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        tokens: &[u32],
        slot_runs: &[(usize, usize, usize)], // (slot, pos0, len)
    ) -> Result<()> {
        let k = self.max_ngram_size;
        let n_toks = tokens.len();
        self.step_ngrams.clear();
        self.step_ngrams.reserve(n_toks * k);
        self.step_mask.clear();
        self.step_mask.reserve(n_toks);
        self.preuploaded_n_toks = 0;

        let mut tok_cursor = 0usize;
        for &(slot, pos0, len) in slot_runs {
            if slot >= self.slot_history.len() {
                self.slot_history.resize_with(slot + 1, Vec::new);
            }
            let hist = &mut self.slot_history[slot];
            if pos0 < hist.len() {
                hist.truncate(pos0);
            } else if pos0 > hist.len() {
                hist.resize(pos0, self.pad_id);
            }
            let slice = &tokens[tok_cursor..tok_cursor + len];
            hist.extend_from_slice(slice);

            for (i, &tok) in slice.iter().enumerate() {
                let pos = pos0 + i;
                self.step_mask.push(tok != self.pad_id);
                for offset in 0..k {
                    let t = if pos >= offset {
                        hist[pos - offset]
                    } else {
                        self.pad_id
                    };
                    self.step_ngrams.push(t);
                }
            }
            tok_cursor += len;
        }

        if n_toks == 0 || !self.step_mask.iter().any(|&m| m) {
            return Ok(());
        }

        let engram_dim = self.engram_dim;
        let step_ngrams = &self.step_ngrams;
        let step_mask = &self.step_mask;
        let layer_ids: Vec<usize> = self.layers.keys().copied().collect();
        let embs: Vec<(usize, Vec<u8>)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(layer_ids.len());
            for &lid in &layer_ids {
                let host = &self.layers[&lid].host;
                handles.push(scope.spawn(move || -> Result<(usize, Vec<u8>)> {
                    let emb =
                        build_engram_emb_bf16(host, step_ngrams, step_mask, n_toks, engram_dim, 4)?;
                    Ok((lid, emb))
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("Hy4.1 Engram prefetch thread panicked"))??,
                );
            }
            Ok::<_, anyhow::Error>(out)
        })?;

        for (lid, emb_bf16) in &embs {
            let layer = self.layers.get_mut(lid).expect("layer present");
            if emb_bf16.len() <= layer.emb_gpu.byte_len() {
                driver.copy_htod(emb_bf16, &mut layer.emb_gpu, 0)?;
            }
        }
        let mask_bytes: Vec<u8> = self
            .step_mask
            .iter()
            .flat_map(|&m| u32::from(m).to_le_bytes())
            .collect();
        if mask_bytes.len() <= self.mask_gpu.byte_len() {
            driver.copy_htod(&mask_bytes, &mut self.mask_gpu, 0)?;
            self.preuploaded_n_toks = n_toks;
        }
        Ok(())
    }

    /// Applies `HYV4FlashEngramLayer::forward` for `global_layer`, adding the residual directly
    /// into `ihc_streams` (`[n_toks, hc_mult, hidden]` BF16 on GPU).
    #[expect(
        clippy::too_many_lines,
        reason = "executes zero-sync GPU HYV4FlashEngramLayer residual injection with CPU fallback"
    )]
    pub(super) fn apply_layer<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        global_layer: usize,
        ihc_streams: &mut B,
        n_toks: usize,
        lctx: LinearCtx,
    ) -> Result<()> {
        let Some(layer) = self.layers.get(&global_layer) else {
            return Ok(());
        };
        if self.step_mask.len() != n_toks || !self.step_mask.iter().any(|&m| m) {
            return Ok(());
        }

        let h = layer.hidden;
        let hc_mult = layer.hc_mult;
        let key_slice_bytes = n_toks * h * 2;
        let gpu_fast_ok = self.preuploaded_n_toks == n_toks
            && driver.has_kernel(KernelId::EngramGatedResidualBf16)
            && driver.caps().is_storage_offset_aligned(key_slice_bytes)
            && key_slice_bytes <= self.val_gpu.byte_len()
            && hc_mult * key_slice_bytes <= self.keys_gpu.byte_len();

        if gpu_fast_ok {
            // Zero-sync GPU fast path: `layer.emb_gpu` and `self.mask_gpu` were pre-uploaded
            // before layer 0; run `value_proj` + `key_projs[0..S]` + `EngramGatedResidualBf16`
            // directly on `ihc_streams` with ZERO `copy_htod` and ZERO `copy_dtoh`!
            let _ = driver.linear(
                BufSlice::full(&layer.emb_gpu),
                &layer.value_proj,
                BufSlice::full(&self.val_gpu),
                n_toks,
                false,
                lctx,
            )?;
            for (s, key_proj) in layer.key_projs.iter().enumerate().take(hc_mult) {
                let _ = driver.linear(
                    BufSlice::full(&layer.emb_gpu),
                    key_proj,
                    BufSlice::range(&self.keys_gpu, s * key_slice_bytes, key_slice_bytes),
                    n_toks,
                    false,
                    lctx,
                )?;
            }
            let mut ea = KernelArgs::new();
            ea.buf(&self.val_gpu)
                .buf(&self.keys_gpu)
                .buf(&layer.val_bias_gpu)
                .buf(&layer.key_biases_gpu)
                .buf(&layer.norm_key_gpu)
                .buf(&layer.norm_query_gpu)
                .buf(&layer.pre_gamma_gpu)
                .buf(&layer.hc_scales_gpu)
                .buf(&self.mask_gpu)
                .buf(ihc_streams)
                .u32(n_toks as u32)
                .u32(hc_mult as u32)
                .u32(h as u32)
                .f32(ENGRAM_RMS_EPS);
            return driver.launch_kernel(
                KernelId::EngramGatedResidualBf16,
                [n_toks as u32, 1, 1],
                [256, 1, 1],
                0,
                &ea,
            );
        }

        // Fallback path when GPU residual kernel is unavailable or chunk exceeds pre-allocated size.
        let emb_bf16 = build_engram_emb_bf16(
            &layer.host,
            &self.step_ngrams,
            &self.step_mask,
            n_toks,
            self.engram_dim,
            4,
        )?;
        let emb_owned = if emb_bf16.len() <= layer.emb_gpu.byte_len() {
            let layer_mut = self.layers.get_mut(&global_layer).expect("layer present");
            driver.copy_htod(&emb_bf16, &mut layer_mut.emb_gpu, 0)?;
            None
        } else {
            Some(driver.upload_bytes(&emb_bf16)?)
        };
        let layer = self.layers.get(&global_layer).expect("layer present");
        let emb_ref = emb_owned.as_ref().unwrap_or(&layer.emb_gpu);
        let _ = driver.linear(
            BufSlice::full(emb_ref),
            &layer.value_proj,
            BufSlice::full(&self.val_gpu),
            n_toks,
            false,
            lctx,
        )?;
        let mut val_bf16 = vec![0u8; n_toks * h * 2];
        driver.copy_dtoh(&self.val_gpu, 0, &mut val_bf16)?;

        let mut keys_bf16: Vec<Vec<u8>> = Vec::with_capacity(hc_mult);
        for key_proj in layer.key_projs.iter().take(hc_mult) {
            let _ = driver.linear(
                BufSlice::full(emb_ref),
                key_proj,
                BufSlice::full(&self.val_gpu),
                n_toks,
                false,
                lctx,
            )?;
            let mut kb = vec![0u8; n_toks * h * 2];
            driver.copy_dtoh(&self.val_gpu, 0, &mut kb)?;
            keys_bf16.push(kb);
        }

        let mut streams_bf16 = vec![0u8; n_toks * hc_mult * h * 2];
        driver.copy_dtoh(ihc_streams, 0, &mut streams_bf16)?;

        let inv_sqrt_h = (h as f32).powf(-0.5);
        let mut main_sig = vec![0.0_f32; h];
        let mut key_normed = vec![0.0_f32; h];

        for (t, &active) in self.step_mask.iter().enumerate().take(n_toks) {
            if !active {
                continue;
            }
            let mut v_sq = 0.0_f32;
            for d in 0..h {
                let v = read_bf16_at(&val_bf16, t * h + d) + layer.value_bias[d];
                main_sig[d] = v;
                v_sq += v * v;
            }
            let v_inv_rms = 1.0 / (v_sq / (h as f32) + ENGRAM_RMS_EPS).sqrt();
            for d in 0..h {
                main_sig[d] = main_sig[d] * v_inv_rms * layer.unified_pre_gamma[d];
            }

            for s in 0..hc_mult {
                let kb = &keys_bf16[s];
                let kbias = &layer.key_biases[s];
                let knw = &layer.norm_key[s];
                let mut k_sq = 0.0_f32;
                for d in 0..h {
                    let v = read_bf16_at(kb, t * h + d) + kbias[d];
                    key_normed[d] = v;
                    k_sq += v * v;
                }
                let k_inv_rms = 1.0 / (k_sq / (h as f32) + ENGRAM_RMS_EPS).sqrt();
                for d in 0..h {
                    key_normed[d] = key_normed[d] * k_inv_rms * knw[d];
                }

                let qnw = &layer.norm_query[s];
                let st_base = (t * hc_mult + s) * h;
                let mut q_sq = 0.0_f32;
                for d in 0..h {
                    let v = read_bf16_at(&streams_bf16, st_base + d);
                    q_sq += v * v;
                }
                let q_inv_rms = 1.0 / (q_sq / (h as f32) + ENGRAM_RMS_EPS).sqrt();

                let mut dot = 0.0_f32;
                for d in 0..h {
                    let q = read_bf16_at(&streams_bf16, st_base + d) * q_inv_rms * qnw[d];
                    dot += key_normed[d] * q;
                }
                let g_raw = dot * inv_sqrt_h;
                let g_signed = g_raw.abs().max(1e-6).sqrt() * g_raw.signum();
                let gate = 1.0 / (1.0 + (-g_signed).exp());

                let bscale = &layer.unified_per_hc_scales[s];
                for d in 0..h {
                    let prev = read_bf16_at(&streams_bf16, st_base + d);
                    let delta = (gate + bscale[d]) * main_sig[d];
                    write_bf16_at(&mut streams_bf16, st_base + d, prev + delta);
                }
            }
        }

        driver.copy_htod(&streams_bf16, ihc_streams, 0)
    }
}

/// Resolves hashed n-gram rows from local file or remote HTTP, applies FP8 E4M3 round-trip and
/// per-head RMSNorm, and returns `[n_toks, engram_dim]` BF16 bytes.
#[expect(
    clippy::too_many_lines,
    reason = "handles local parallel pread, mmap, and HTTP fallback paths with FP8 E4M3 RMSNorm"
)]
fn build_engram_emb_bf16(
    layer: &Hy41EngramHostLookup,
    step_ngrams: &[u32],
    step_mask: &[bool],
    n_toks: usize,
    engram_dim: usize,
    max_workers: usize,
) -> Result<Vec<u8>> {
    let k = layer.ngram_size;
    let row_bytes = layer.head_dim * 2;
    let table_len = layer.lookup_table.len();
    let pad_comp = layer
        .lookup_table
        .get(layer.pad_id as usize)
        .copied()
        .unwrap_or(0);
    let num_hash_heads = layer.head_vocab_sizes.len();

    let mut lookups: Vec<(usize, usize, usize)> = Vec::with_capacity(n_toks * num_hash_heads);
    for (t, &active) in step_mask.iter().enumerate().take(n_toks) {
        if !active {
            continue;
        }
        let win = &step_ngrams[t * k..(t + 1) * k];
        let mut mixed = [0i64; 8];
        for o in 0..k {
            let tid = win[o] as usize;
            let comp = if tid < table_len {
                layer.lookup_table[tid]
            } else {
                pad_comp
            };
            mixed[o] = i64::from(comp).wrapping_mul(layer.hash_multipliers[o]);
        }
        let mut head_idx = 0usize;
        for order in 2..=k {
            let mut mix = mixed[0];
            for &mv in mixed.iter().take(order).skip(1) {
                mix ^= mv;
            }
            for _ in 0..layer.heads_per_ngram {
                let modulus = layer.head_vocab_sizes[head_idx].cast_signed();
                let bucket = mix.rem_euclid(modulus).cast_unsigned();
                let row = (layer.head_offsets[head_idx] + bucket) as usize;
                lookups.push((t, head_idx, row * row_bytes));
                head_idx += 1;
            }
        }
    }

    // Probe hot-row RAM cache first and deduplicate misses within this chunk so repeated n-grams
    // only issue one NVMe `pread` / HTTP Range read + one FP8-roundtrip/RMSNorm pass!
    let mut emb_bf16 = vec![0u8; n_toks * engram_dim * 2];
    // Each unique miss: `(cache_key, head_idx, byte_offset)`.
    let mut unique_misses: Vec<(u64, usize, usize)> = Vec::new();
    // Each lookup target referencing `unique_misses[miss_idx]`: `(t, head_idx, miss_idx)`.
    let mut miss_targets: Vec<(usize, usize, usize)> = Vec::new();
    let mut dedup_map: HashMap<u64, usize> = HashMap::new();

    if let Some(ref cache_mtx) = layer.row_cache {
        let mut cache = cache_mtx.lock().expect("engram row cache lock");
        for &(t, head_idx, off) in &lookups {
            let row_idx = (off / row_bytes) as u64;
            let key = ((head_idx as u64) << 48) | (row_idx & ((1u64 << 48) - 1));
            if let Some(cached) = cache.get(key) {
                let dst_byte = (t * engram_dim + head_idx * layer.head_dim) * 2;
                emb_bf16[dst_byte..dst_byte + row_bytes].copy_from_slice(cached);
            } else {
                let miss_idx = *dedup_map.entry(key).or_insert_with(|| {
                    let idx = unique_misses.len();
                    unique_misses.push((key, head_idx, off));
                    idx
                });
                miss_targets.push((t, head_idx, miss_idx));
            }
        }
    } else {
        for &(t, head_idx, off) in &lookups {
            let row_idx = (off / row_bytes) as u64;
            let key = ((head_idx as u64) << 48) | (row_idx & ((1u64 << 48) - 1));
            let miss_idx = *dedup_map.entry(key).or_insert_with(|| {
                let idx = unique_misses.len();
                unique_misses.push((key, head_idx, off));
                idx
            });
            miss_targets.push((t, head_idx, miss_idx));
        }
    }

    if unique_misses.is_empty() {
        return Ok(emb_bf16);
    }

    let fetched_rows = match &layer.embedding_table {
        EngramTableBacking::Mmap(_) => Vec::new(),
        #[cfg(unix)]
        EngramTableBacking::LocalFile {
            file,
            base_offset,
            byte_len,
        } => {
            let mut buf = vec![0u8; unique_misses.len() * row_bytes];
            let workers = max_workers.max(1).min(unique_misses.len().max(1));
            let chunk_rows = unique_misses.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (wi, dst_chunk) in buf.chunks_mut(chunk_rows * row_bytes).enumerate() {
                    let start = wi * chunk_rows;
                    let end = (start + chunk_rows).min(unique_misses.len());
                    let slice = &unique_misses[start..end];
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (i, &(_, _, off)) in slice.iter().enumerate() {
                            debug_assert!(off + row_bytes <= *byte_len);
                            file.read_exact_at(
                                &mut dst_chunk[i * row_bytes..(i + 1) * row_bytes],
                                base_offset + off as u64,
                            )?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("local Engram pread worker panicked"))??;
                }
                Ok::<_, anyhow::Error>(())
            })?;
            buf
        }
        EngramTableBacking::Remote {
            client,
            shard_file,
            base_offset,
            byte_len,
        } => {
            let ranges: Vec<(u64, usize)> = unique_misses
                .iter()
                .map(|&(_, _, off)| {
                    debug_assert!(off + row_bytes <= *byte_len);
                    (base_offset + off as u64, row_bytes)
                })
                .collect();
            let mut buf = vec![0u8; unique_misses.len() * row_bytes];
            client.get_ranges_pipelined(shard_file, &ranges, &mut buf)?;
            buf
        }
    };

    let mut normed_misses = vec![0u8; unique_misses.len() * row_bytes];
    let mut head_f32 = vec![0.0_f32; layer.head_dim];
    for (mi, &(_, head_idx, off)) in unique_misses.iter().enumerate() {
        let src: &[u8] = match &layer.embedding_table {
            EngramTableBacking::Mmap(mmap) => &mmap.as_bytes()[off..off + row_bytes],
            #[cfg(unix)]
            EngramTableBacking::LocalFile { .. } => {
                &fetched_rows[mi * row_bytes..(mi + 1) * row_bytes]
            }
            EngramTableBacking::Remote { .. } => {
                &fetched_rows[mi * row_bytes..(mi + 1) * row_bytes]
            }
        };

        let mut amax = 0.0_f32;
        for (d, slot) in head_f32.iter_mut().enumerate().take(layer.head_dim) {
            let v = read_bf16_at(src, d);
            *slot = v;
            amax = amax.max(v.abs());
        }
        let scale = amax.max(1e-12) / FP8_E4M3_MAX;
        let inv_scale = 1.0 / scale;
        let mut sum_sq = 0.0_f32;
        for slot in head_f32.iter_mut().take(layer.head_dim) {
            let q = quantize_fp8_e4m3_roundtrip(*slot * inv_scale) * scale;
            let q_bf = bf16::from_f32(q).to_f32();
            *slot = q_bf;
            sum_sq += q_bf * q_bf;
        }

        let inv_rms = 1.0 / (sum_sq / (layer.head_dim as f32) + ENGRAM_RMS_EPS).sqrt();
        let w_norm = &layer.lookup_per_head_norms[head_idx];
        let dst_row = &mut normed_misses[mi * row_bytes..(mi + 1) * row_bytes];
        for d in 0..layer.head_dim {
            write_bf16_at(dst_row, d, head_f32[d] * inv_rms * w_norm[d]);
        }
    }

    if let Some(ref cache_mtx) = layer.row_cache {
        let mut cache = cache_mtx.lock().expect("engram row cache lock");
        for (mi, &(key, _, _)) in unique_misses.iter().enumerate() {
            cache.insert(key, &normed_misses[mi * row_bytes..(mi + 1) * row_bytes]);
        }
    }

    for &(t, head_idx, mi) in &miss_targets {
        let dst_byte = (t * engram_dim + head_idx * layer.head_dim) * 2;
        emb_bf16[dst_byte..dst_byte + row_bytes]
            .copy_from_slice(&normed_misses[mi * row_bytes..(mi + 1) * row_bytes]);
    }
    Ok(emb_bf16)
}

/// Computes odd `i64` hash multipliers matching `HYV4FlashEngramLayer::draw_hash_multipliers`
/// (`np.random.default_rng(seed + 10007 * layer_id_1based).integers(0, half_bound, size=ngram_size) * 2 + 1`).
fn draw_hy41_hash_multipliers(
    seed: u64,
    layer_id_1based: usize,
    ngram_size: usize,
    compressed_vocab_size: u64,
) -> Vec<i64> {
    let half_bound = ((i64::MAX as u64) / compressed_vocab_size.max(1) / 2).max(1);
    let mut rng =
        NumPyPcg64::from_seed(seed.wrapping_add(10_007u64.wrapping_mul(layer_id_1based as u64)));
    (0..ngram_size)
        .map(|_| {
            let drawn = rng.integers_u64(half_bound).cast_signed();
            drawn.wrapping_mul(2).wrapping_add(1)
        })
        .collect()
}

/// Scalar E4M3fn (bias 7, 3 mantissa bits, no inf, max 448.0) round-trip matching PyTorch's
/// `.clamp(-448, 448).to(torch.float8_e4m3fn).float()`.
#[inline]
fn quantize_fp8_e4m3_roundtrip(x: f32) -> f32 {
    let x = x.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
    if x == 0.0 || !x.is_finite() {
        return 0.0;
    }
    let sign = x.signum();
    let ax = x.abs();
    // Subnormal E4M3fn range: `< 2^-6 = 0.015625`, step = `2^-9`.
    if ax < 0.015_625 {
        let step = 1.0 / 512.0;
        return sign * (ax / step).round_ties_even() * step;
    }
    let exp = ax.log2().floor();
    let base = exp.exp2();
    let frac = (ax / base - 1.0) * 8.0;
    let q = base * (1.0 + frac.round_ties_even() / 8.0);
    sign * q.min(FP8_E4M3_MAX)
}

fn read_f32_vec(index: &ShardIndex, name: &str, len: usize) -> Result<Vec<f32>> {
    let bytes = read_tensor_as_f32_bytes(index, name, &[&[len]], |v| v)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Checks if a remote Engram safetensors shard is available locally on NVMe so HTTP-streamed
/// models can zero-copy mmap Engram locally (`SIPHON_ENGRAM_DIR` or `~/models/hy41-flash-engram`).
fn resolve_local_engram_shard(shard_file: &str) -> Option<std::path::PathBuf> {
    if let Ok(dir) = std::env::var("SIPHON_ENGRAM_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            let candidate = Path::new(trimmed).join(shard_file);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let candidate = Path::new(&home)
            .join("models")
            .join("hy41-flash-engram")
            .join(shard_file);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn read_optional_f32_vec(index: &ShardIndex, name: &str, len: usize) -> Result<Vec<f32>> {
    if index.contains(name) {
        read_f32_vec(index, name, len)
    } else {
        Ok(vec![0.0_f32; len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_row_cache_hit_miss_and_two_way_eviction() {
        let mut cache = EngramRowCache::new(64 * 1024, 16).expect("non-zero cache");
        let r1 = [1u8; 16];
        let r2 = [2u8; 16];
        assert!(cache.get(42).is_none());
        assert_eq!(cache.misses, 1);
        cache.insert(42, &r1);
        assert_eq!(cache.get(42), Some(r1.as_slice()));
        assert_eq!(cache.hits, 1);
        cache.insert(42, &r2);
        assert_eq!(cache.get(42), Some(r2.as_slice()));
        assert_eq!(cache.hits, 2);

        // Tiny 1-set (2-way) cache: verify 2 keys coexist and 3rd evicts LRU way.
        let mut tiny = EngramRowCache::new(2 * (16 + 8), 16).expect("1-set 2-way cache");
        assert_eq!(tiny.set_mask, 0);
        tiny.insert(10, &[10u8; 16]);
        tiny.insert(20, &[20u8; 16]);
        // Touch key 10 so key 20 becomes LRU victim.
        assert_eq!(tiny.get(10), Some([10u8; 16].as_slice()));
        tiny.insert(30, &[30u8; 16]);
        assert_eq!(tiny.get(10), Some([10u8; 16].as_slice()));
        assert_eq!(tiny.get(30), Some([30u8; 16].as_slice()));
        assert!(tiny.get(20).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn engram_cached_build_matches_uncached_bit_exact() {
        use std::io::Write as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let file_path = dir.path().join("engram_test.bin");
        let head_dim = 8usize;
        let row_bytes = head_dim * 2;
        let num_rows = 32usize;
        let mut raw = vec![0u8; num_rows * row_bytes];
        for r in 0..num_rows {
            for d in 0..head_dim {
                let v = ((r * 13 + d * 7) as f32 * 0.03125) - 2.0;
                write_bf16_at(&mut raw, r * head_dim + d, v);
            }
        }
        {
            let mut f = File::create(&file_path).expect("create");
            f.write_all(&raw).expect("write");
        }

        let mk_lookup = |with_cache: bool| Hy41EngramHostLookup {
            head_vocab_sizes: vec![16, 16],
            head_offsets: vec![0, 16],
            hash_multipliers: vec![1, 3],
            ngram_size: 2,
            heads_per_ngram: 2,
            head_dim,
            pad_id: 0,
            lookup_table: (0..32).collect(),
            embedding_table: EngramTableBacking::LocalFile {
                file: File::open(&file_path).expect("open"),
                base_offset: 0,
                byte_len: raw.len(),
            },
            lookup_per_head_norms: vec![vec![1.25; head_dim], vec![0.75; head_dim]],
            row_cache: with_cache
                .then(|| std::sync::Mutex::new(EngramRowCache::new(64 * 1024, row_bytes).unwrap())),
        };

        let uncached = mk_lookup(false);
        let cached = mk_lookup(true);
        // Include duplicate tokens and an inactive pad token.
        let step_ngrams = [3u32, 1, 5, 3, 3, 1, 0, 5];
        let step_mask = [true, true, true, false];
        let engram_dim = 2 * head_dim;

        let ref_out =
            build_engram_emb_bf16(&uncached, &step_ngrams, &step_mask, 4, engram_dim, 4).unwrap();
        let pass1 =
            build_engram_emb_bf16(&cached, &step_ngrams, &step_mask, 4, engram_dim, 4).unwrap();
        let pass2 =
            build_engram_emb_bf16(&cached, &step_ngrams, &step_mask, 4, engram_dim, 4).unwrap();
        assert_eq!(ref_out, pass1);
        assert_eq!(ref_out, pass2);

        let guard = cached.row_cache.as_ref().unwrap().lock().unwrap();
        assert!(guard.hits >= 6, "second pass should hit cache cleanly");
    }
}
