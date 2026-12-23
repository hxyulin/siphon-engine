//! Host-side zero-copy `mmap` / owned-RAM `T16` expert storage, residency telemetry, and
//! VRAM-aware auto-sizing planner for Hybrid GPU+CPU `T16` MoE execution.

use super::Dsv41CudaOptions;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{Dsv41Config, Dsv41ExpertWeight, Dsv41LayerWeights};
use crate::dsv41_pack::{Dsv41LayerQuantSpec, Dsv41QuantManifest};
use crate::t16::t16_chunk_bytes;
use crate::t16_simd::T16HostExpertView;
use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaStream;
use memmap2::Mmap;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const AUTO_RESERVE_BYTES_LARGE_GPU: u64 = 1792 * 1024 * 1024;
const LARGE_GPU_VRAM_THRESHOLD: u64 = 20 * 1024 * 1024 * 1024;

// ---------------------------------------------------------------------------
// 1. Public Hybrid Telemetry
// ---------------------------------------------------------------------------

/// Aggregated residency and hit-rate telemetry for Hybrid GPU+CPU `T16` MoE layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dsv41HybridMoeStats {
    pub num_hybrid_layers: usize,
    pub slots_per_layer_min: usize,
    pub slots_per_layer_max: usize,
    pub total_experts_per_layer: usize,
    pub gpu_cache_bytes: u64,
    pub host_store_bytes: u64,
    pub total_expert_calls: u64,
    pub gpu_hits: u64,
    pub cpu_misses: u64,
    pub prefetch_launched: u64,
    pub prefetch_hits: u64,
    pub promotions: u64,
}

impl Dsv41HybridMoeStats {
    /// Fraction of routed expert invocations served from GPU VRAM (`0.0..=1.0`).
    #[must_use]
    pub fn gpu_hit_rate(&self) -> f64 {
        if self.total_expert_calls == 0 {
            0.0
        } else {
            self.gpu_hits as f64 / self.total_expert_calls as f64
        }
    }

    /// Fraction of launched Rung-0 lookahead prefetches that resulted in a GPU cache hit.
    #[must_use]
    pub fn prefetch_hit_rate(&self) -> f64 {
        if self.prefetch_launched == 0 {
            0.0
        } else {
            self.prefetch_hits as f64 / self.prefetch_launched as f64
        }
    }

    /// Formats a concise single-line `[dsv41-hybrid]` summary.
    #[must_use]
    pub fn format_summary(&self) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        let slots_str = if self.slots_per_layer_min == self.slots_per_layer_max {
            format!(
                "{}/{}",
                self.slots_per_layer_min, self.total_experts_per_layer
            )
        } else {
            format!(
                "{}..{}/{}",
                self.slots_per_layer_min, self.slots_per_layer_max, self.total_experts_per_layer
            )
        };
        if self.total_expert_calls == 0 {
            format!(
                "[dsv41-hybrid] layers={} slots/layer={slots_str} | GPU cache={:.2} GiB | Host store={:.2} GiB",
                self.num_hybrid_layers,
                self.gpu_cache_bytes as f64 / GIB,
                self.host_store_bytes as f64 / GIB,
            )
        } else {
            let miss_pct = 100.0 * (self.cpu_misses as f64 / self.total_expert_calls as f64);
            format!(
                "[dsv41-hybrid] layers={} slots/layer={slots_str} | GPU cache={:.2} GiB | Host store={:.2} GiB | calls={} gpu_hit={:.1}% cpu_miss={:.1}% prefetch_hit={:.1}% ({}/{}) promotions={}",
                self.num_hybrid_layers,
                self.gpu_cache_bytes as f64 / GIB,
                self.host_store_bytes as f64 / GIB,
                self.total_expert_calls,
                100.0 * self.gpu_hit_rate(),
                miss_pct,
                100.0 * self.prefetch_hit_rate(),
                self.prefetch_hits,
                self.prefetch_launched,
                self.promotions,
            )
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Copy Host T16 Expert Store (Mmap or In-Memory Owned)
// ---------------------------------------------------------------------------

/// Shared file/mmap registry so each `.safetensors` shard backing host `T16` experts is opened
/// and mapped exactly once across all 40 layers.
#[derive(Default)]
pub(super) struct HostT16MmapPool {
    shards: HashMap<PathBuf, (Arc<File>, Arc<Mmap>)>,
    pinned_paths: BTreeSet<PathBuf>,
    hot_experts_by_layer: HashMap<usize, Vec<usize>>,
}

impl HostT16MmapPool {
    /// Optionally loads per-layer hot-expert frequency order from `SIPHON_HYBRID_FREQ_JSON` or
    /// `<model_dir>/expert_hot_order.json` so GPU expert LRU caches pre-warm with the hottest
    /// Zipfian experts instead of arbitrary `0..cap_slots`.
    pub(super) fn load_hot_order_optional(&mut self, model_dir: &Path) {
        let candidate = std::env::var_os("SIPHON_HYBRID_FREQ_JSON")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let p = model_dir.join("expert_hot_order.json");
                p.is_file().then_some(p)
            });
        let Some(path) = candidate else {
            return;
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
            return;
        };
        if let Some(arr) = val.get("layers").and_then(serde_json::Value::as_array) {
            for item in arr {
                let Some(lid) = item
                    .get("layer_id")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                else {
                    continue;
                };
                if let Some(counts) = item.get("counts").and_then(serde_json::Value::as_array) {
                    let mut pairs: Vec<(usize, u64)> = counts
                        .iter()
                        .enumerate()
                        .map(|(idx, c)| (idx, c.as_u64().unwrap_or(0)))
                        .collect();
                    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    self.hot_experts_by_layer
                        .insert(lid, pairs.into_iter().map(|(i, _)| i).collect());
                } else if let Some(order) = item.get("order").and_then(serde_json::Value::as_array)
                {
                    let ids: Vec<usize> = order
                        .iter()
                        .filter_map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                        .collect();
                    if !ids.is_empty() {
                        self.hot_experts_by_layer.insert(lid, ids);
                    }
                }
            }
        } else if let Some(map) = val.get("layers").and_then(serde_json::Value::as_object) {
            for (k, v) in map {
                let Ok(lid) = k.parse::<usize>() else {
                    continue;
                };
                if let Some(order) = v.as_array() {
                    let ids: Vec<usize> = order
                        .iter()
                        .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                        .collect();
                    if !ids.is_empty() {
                        self.hot_experts_by_layer.insert(lid, ids);
                    }
                }
            }
        }
        if !self.hot_experts_by_layer.is_empty() {
            eprintln!(
                "[dsv41-hybrid] loaded Zipfian hot-expert pre-warm order for {} layers from {}",
                self.hot_experts_by_layer.len(),
                path.display()
            );
        }
    }

    pub(super) fn hot_order_for_layer(&self, layer_id: usize) -> Option<&[usize]> {
        self.hot_experts_by_layer.get(&layer_id).map(Vec::as_slice)
    }
    fn open_or_get(&mut self, path: &Path) -> Result<(Arc<File>, Arc<Mmap>)> {
        if let Some((f, m)) = self.shards.get(path) {
            return Ok((Arc::clone(f), Arc::clone(m)));
        }
        let file = Arc::new(
            File::open(path).with_context(|| format!("opening T16 shard {}", path.display()))?,
        );
        // SAFETY: checkpoint `.safetensors` files are immutable for the engine's lifetime.
        let mmap = Arc::new(
            unsafe { Mmap::map(file.as_ref()) }
                .with_context(|| format!("mmapping T16 shard {}", path.display()))?,
        );
        let key = path.to_path_buf();
        self.pinned_paths.insert(key.clone());
        self.shards
            .insert(key, (Arc::clone(&file), Arc::clone(&mmap)));
        Ok((file, mmap))
    }

    pub(super) const fn pinned_paths(&self) -> &BTreeSet<PathBuf> {
        &self.pinned_paths
    }

    /// Spawns a non-blocking background thread issuing `MADV_WILLNEED` across mapped `T16` expert
    /// shards when available host RAM exceeds `total_routed_bytes + 4 GiB`, warming OS page cache
    /// so even the first prompt runs at warm DDR5 speed without blocking startup.
    pub(super) fn spawn_willneed_warmup(&self, total_routed_bytes: u64) {
        if self.shards.is_empty() || total_routed_bytes == 0 {
            return;
        }
        #[cfg(target_os = "linux")]
        {
            const HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
            let Some(avail_bytes) = read_linux_mem_available_bytes() else {
                return;
            };
            if avail_bytes <= total_routed_bytes.saturating_add(HEADROOM_BYTES) {
                return;
            }
            let mmaps: Vec<Arc<Mmap>> = self.shards.values().map(|(_, m)| Arc::clone(m)).collect();
            let _ = std::thread::Builder::new()
                .name("t16-mmap-warmup".to_owned())
                .spawn(move || {
                    for m in mmaps {
                        let _ = m.advise(memmap2::Advice::WillNeed);
                    }
                });
        }
        #[cfg(not(target_os = "linux"))]
        let _ = total_routed_bytes;
    }
}

#[cfg(target_os = "linux")]
fn read_linux_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

enum HostT16ByteSlice {
    Mmap {
        _file: Arc<File>,
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
    Owned(Vec<u8>),
}

impl HostT16ByteSlice {
    #[inline]
    pub(super) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap {
                mmap, offset, len, ..
            } => &mmap[*offset..*offset + *len],
            Self::Owned(v) => v.as_slice(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Mmap { len, .. } => *len,
            Self::Owned(v) => v.len(),
        }
    }
}

/// Zero-copy host store for all routed `T16` experts (`W1`, `W3`, `W2`) of one decoder layer.
pub(super) struct HostT16LayerStore {
    pub(super) num_experts: usize,
    pub(super) w1_k: u32,
    pub(super) w3_k: u32,
    pub(super) w2_k: u32,
    pub(super) group_shift: u32,
    pub(super) w1_exp_code_bytes: usize,
    pub(super) w1_exp_scale_bytes: usize,
    pub(super) w3_exp_code_bytes: usize,
    pub(super) w3_exp_scale_bytes: usize,
    pub(super) w2_exp_code_bytes: usize,
    pub(super) w2_exp_scale_bytes: usize,
    w1_codes: HostT16ByteSlice,
    w1_scales_le: HostT16ByteSlice,
    w3_codes: HostT16ByteSlice,
    w3_scales_le: HostT16ByteSlice,
    w2_codes: HostT16ByteSlice,
    w2_scales_le: HostT16ByteSlice,
}

struct InMemoryT16Ref<'a> {
    k_bits: u32,
    group_shift: u32,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    codes: &'a [u8],
    scales: &'a [u16],
}

fn extract_in_memory_t16(w: &Dsv41ExpertWeight) -> Option<InMemoryT16Ref<'_>> {
    macro_rules! arm {
        ($k:expr, $c:expr, $s:expr, $ne:expr, $od:expr, $id:expr, $gs:expr) => {
            Some(InMemoryT16Ref {
                k_bits: $k,
                group_shift: *$gs,
                num_experts: *$ne,
                out_dim: *$od,
                in_dim: *$id,
                codes: $c,
                scales: $s,
            })
        };
    }
    match w {
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(2, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(3, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(4, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(5, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(6, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(7, codes, scales, num_experts, out_dim, in_dim, group_shift),
        Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => arm!(8, codes, scales, num_experts, out_dim, in_dim, group_shift),
        _ => None,
    }
}

fn t16_expert_strides(
    w1_k: u32,
    w3_k: u32,
    w2_k: u32,
    gs: u32,
    d: usize,
    inter: usize,
) -> Option<[usize; 6]> {
    let shift = gs & 0x1fff_ffff;
    if w1_k != w3_k || !d.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return None;
    }
    Some([
        inter * (d / 256) * t16_chunk_bytes(w1_k),
        inter * (d >> shift) * 2,
        inter * (d / 256) * t16_chunk_bytes(w3_k),
        inter * (d >> shift) * 2,
        d * (inter / 256) * t16_chunk_bytes(w2_k),
        d * (inter >> shift) * 2,
    ])
}

fn u16_slice_to_le_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn map_hybrid_t16_tensor(
    reader: &SafetensorsShardIndex,
    mmap_pool: &mut HostT16MmapPool,
    name: &str,
    expected: usize,
    allow_ue4m4: bool,
) -> Result<HostT16ByteSlice> {
    let loc = reader.tensor_loc(name)?;
    if allow_ue4m4 && loc.dtype == "U8" {
        let expected_u8 = expected / 2;
        ensure!(
            loc.byte_len == expected_u8,
            "hybrid T16 UE4M4 scale `{name}` byte_len ({}) != expected ({expected_u8})",
            loc.byte_len
        );
        let (_file, mmap) = mmap_pool.open_or_get(&loc.shard_path)?;
        let offset = usize::try_from(loc.abs_offset)?;
        ensure!(
            offset + expected_u8 <= mmap.len(),
            "hybrid T16 UE4M4 scale `{name}` range {}..{} exceeds mmap len {}",
            offset,
            offset + expected_u8,
            mmap.len()
        );
        let mut f16_le = Vec::with_capacity(expected);
        for &b in &mmap[offset..offset + expected_u8] {
            f16_le.extend_from_slice(&siphon_kernels::t16_ue4m4_to_f16_bits(b).to_le_bytes());
        }
        return Ok(HostT16ByteSlice::Owned(f16_le));
    }
    ensure!(
        loc.byte_len == expected,
        "hybrid T16 tensor `{name}` byte_len ({}) != expected ({expected})",
        loc.byte_len
    );
    let (file, mmap) = mmap_pool.open_or_get(&loc.shard_path)?;
    let offset = usize::try_from(loc.abs_offset)?;
    ensure!(
        offset + expected <= mmap.len(),
        "hybrid T16 tensor `{name}` range {}..{} exceeds mmap len {}",
        offset,
        offset + expected,
        mmap.len()
    );
    Ok(HostT16ByteSlice::Mmap {
        _file: file,
        mmap,
        offset,
        len: expected,
    })
}

impl HostT16LayerStore {
    /// Opens zero-copy `mmap` slices for all 6 packed `T16` tensors of layer `prefix`.
    pub(super) fn from_reader(
        reader: &SafetensorsShardIndex,
        mmap_pool: &mut HostT16MmapPool,
        prefix: &str,
        spec: &Dsv41LayerQuantSpec,
        num_experts: usize,
        d: usize,
        inter: usize,
    ) -> Result<Option<Self>> {
        let (Some(w1_k), Some(w3_k), Some(w2_k)) = (
            spec.w1.t16_k_bits(),
            spec.w3.t16_k_bits(),
            spec.w2.t16_k_bits(),
        ) else {
            return Ok(None);
        };
        let eff_gs = spec.effective_group_shift(spec.w1);
        let Some([w1c, w1s, w3c, w3s, w2c, w2s]) =
            t16_expert_strides(w1_k, w3_k, w2_k, eff_gs, d, inter)
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            num_experts,
            w1_k,
            w3_k,
            w2_k,
            group_shift: eff_gs,
            w1_exp_code_bytes: w1c,
            w1_exp_scale_bytes: w1s,
            w3_exp_code_bytes: w3c,
            w3_exp_scale_bytes: w3s,
            w2_exp_code_bytes: w2c,
            w2_exp_scale_bytes: w2s,
            w1_codes: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w1.weight"),
                num_experts * w1c,
                false,
            )?,
            w1_scales_le: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w1.scale"),
                num_experts * w1s,
                true,
            )?,
            w3_codes: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w3.weight"),
                num_experts * w3c,
                false,
            )?,
            w3_scales_le: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w3.scale"),
                num_experts * w3s,
                true,
            )?,
            w2_codes: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w2.weight"),
                num_experts * w2c,
                false,
            )?,
            w2_scales_le: map_hybrid_t16_tensor(
                reader,
                mmap_pool,
                &format!("{prefix}.experts.w2.scale"),
                num_experts * w2s,
                true,
            )?,
        }))
    }

    /// Builds an owned host store from in-memory [`Dsv41ExpertWeight`]s (for synthetic tests).
    pub(super) fn from_in_memory(
        w1: &Dsv41ExpertWeight,
        w2: &Dsv41ExpertWeight,
        w3: &Dsv41ExpertWeight,
        d: usize,
        inter: usize,
    ) -> Result<Option<Self>> {
        let (Some(r1), Some(r2), Some(r3)) = (
            extract_in_memory_t16(w1),
            extract_in_memory_t16(w2),
            extract_in_memory_t16(w3),
        ) else {
            return Ok(None);
        };
        let n = r1.num_experts;
        if r1.group_shift != r2.group_shift
            || r1.group_shift != r3.group_shift
            || n != r2.num_experts
            || n != r3.num_experts
            || r1.out_dim != inter
            || r1.in_dim != d
            || r3.out_dim != inter
            || r3.in_dim != d
            || r2.out_dim != d
            || r2.in_dim != inter
        {
            return Ok(None);
        }
        let Some([w1c, w1s, w3c, w3s, w2c, w2s]) =
            t16_expert_strides(r1.k_bits, r3.k_bits, r2.k_bits, r1.group_shift, d, inter)
        else {
            return Ok(None);
        };
        ensure!(r1.codes.len() == n * w1c && r1.scales.len() * 2 == n * w1s);
        ensure!(r3.codes.len() == n * w3c && r3.scales.len() * 2 == n * w3s);
        ensure!(r2.codes.len() == n * w2c && r2.scales.len() * 2 == n * w2s);
        Ok(Some(Self {
            num_experts: n,
            w1_k: r1.k_bits,
            w3_k: r3.k_bits,
            w2_k: r2.k_bits,
            group_shift: r1.group_shift,
            w1_exp_code_bytes: w1c,
            w1_exp_scale_bytes: w1s,
            w3_exp_code_bytes: w3c,
            w3_exp_scale_bytes: w3s,
            w2_exp_code_bytes: w2c,
            w2_exp_scale_bytes: w2s,
            w1_codes: HostT16ByteSlice::Owned(r1.codes.to_vec()),
            w1_scales_le: HostT16ByteSlice::Owned(u16_slice_to_le_bytes(r1.scales)),
            w3_codes: HostT16ByteSlice::Owned(r3.codes.to_vec()),
            w3_scales_le: HostT16ByteSlice::Owned(u16_slice_to_le_bytes(r3.scales)),
            w2_codes: HostT16ByteSlice::Owned(r2.codes.to_vec()),
            w2_scales_le: HostT16ByteSlice::Owned(u16_slice_to_le_bytes(r2.scales)),
        }))
    }

    #[inline]
    pub(super) fn prefix_slices(&self, cap_slots: usize) -> [&[u8]; 6] {
        [
            &self.w1_codes.as_bytes()[..cap_slots * self.w1_exp_code_bytes],
            &self.w1_scales_le.as_bytes()[..cap_slots * self.w1_exp_scale_bytes],
            &self.w3_codes.as_bytes()[..cap_slots * self.w3_exp_code_bytes],
            &self.w3_scales_le.as_bytes()[..cap_slots * self.w3_exp_scale_bytes],
            &self.w2_codes.as_bytes()[..cap_slots * self.w2_exp_code_bytes],
            &self.w2_scales_le.as_bytes()[..cap_slots * self.w2_exp_scale_bytes],
        ]
    }

    #[inline]
    pub(super) fn expert_view(&self, e: usize) -> T16HostExpertView<'_> {
        T16HostExpertView {
            w1_codes: &self.w1_codes.as_bytes()
                [e * self.w1_exp_code_bytes..(e + 1) * self.w1_exp_code_bytes],
            w1_scales_le: &self.w1_scales_le.as_bytes()
                [e * self.w1_exp_scale_bytes..(e + 1) * self.w1_exp_scale_bytes],
            w1_k: self.w1_k,
            w3_codes: &self.w3_codes.as_bytes()
                [e * self.w3_exp_code_bytes..(e + 1) * self.w3_exp_code_bytes],
            w3_scales_le: &self.w3_scales_le.as_bytes()
                [e * self.w3_exp_scale_bytes..(e + 1) * self.w3_exp_scale_bytes],
            w3_k: self.w3_k,
            w2_codes: &self.w2_codes.as_bytes()
                [e * self.w2_exp_code_bytes..(e + 1) * self.w2_exp_code_bytes],
            w2_scales_le: &self.w2_scales_le.as_bytes()
                [e * self.w2_exp_scale_bytes..(e + 1) * self.w2_exp_scale_bytes],
            w2_k: self.w2_k,
            group_shift: self.group_shift,
        }
    }

    #[inline]
    pub(super) const fn bytes_per_expert(&self) -> usize {
        self.w1_exp_code_bytes
            + self.w1_exp_scale_bytes
            + self.w3_exp_code_bytes
            + self.w3_exp_scale_bytes
            + self.w2_exp_code_bytes
            + self.w2_exp_scale_bytes
    }

    #[inline]
    pub(super) fn total_bytes(&self) -> u64 {
        (self.w1_codes.len()
            + self.w1_scales_le.len()
            + self.w3_codes.len()
            + self.w3_scales_le.len()
            + self.w2_codes.len()
            + self.w2_scales_le.len()) as u64
    }
}

// ---------------------------------------------------------------------------
// 3. Auto-Sizing Planner (Full-VRAM vs Hybrid Per-Layer Slot Cap)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub(super) struct HybridSlotPlan {
    pub(super) slots_by_layer: BTreeMap<usize, usize>,
}

impl HybridSlotPlan {
    #[inline]
    pub(super) fn slots_for(&self, layer_id: usize) -> Option<usize> {
        self.slots_by_layer.get(&layer_id).copied()
    }
}

fn fill_slots_from_budget(
    eligible: &[(usize, usize, usize)],
    budget: u64,
) -> (HybridSlotPlan, usize, usize, u64) {
    let per_layer_budget = budget / (eligible.len() as u64).max(1);
    let mut plan = HybridSlotPlan::default();
    let mut min_slots = usize::MAX;
    let mut max_slots = 0usize;
    let mut cache_bytes = 0u64;
    for &(l, n_exp, bpe) in eligible {
        let slots =
            ((per_layer_budget / (bpe as u64).max(1)) as usize).clamp(1, n_exp.saturating_sub(1));
        if slots < n_exp {
            plan.slots_by_layer.insert(l, slots);
            min_slots = min_slots.min(slots);
            max_slots = max_slots.max(slots);
            cache_bytes += (slots as u64) * (bpe as u64);
        }
    }
    (plan, min_slots, max_slots, cache_bytes)
}

fn sum_stage_dense_bytes(
    reader: &SafetensorsShardIndex,
    stage_start: usize,
    stage_end: usize,
    cfg: &Dsv41Config,
    options: Dsv41CudaOptions,
) -> u64 {
    let (is_first, is_last) = (stage_start == 0, stage_end == cfg.num_hidden_layers);
    let reserve_mtp = is_last
        && options.reserve_dspark_vram
        && cfg.dspark_block_size > 0
        && cfg.num_nextn_predict_layers > 0;
    let mut dense_bytes = 0u64;
    let mut has_mtp_tensors = false;
    for (name, loc) in &reader.tensors {
        if let Some(rest) = name.strip_prefix("layers.") {
            if let Some((num_str, tail)) = rest.split_once('.')
                && let Ok(lid) = num_str.parse::<usize>()
                && lid >= stage_start
                && lid < stage_end
                && !tail.starts_with("ffn.experts.")
                && !tail.starts_with("engram.embed.")
            {
                dense_bytes += loc.byte_len as u64;
            }
        } else if reserve_mtp && name.starts_with("mtp.") {
            has_mtp_tensors = true;
            dense_bytes += if options.int8_lm_head && name.ends_with("markov_head.head.weight") {
                (loc.byte_len / 2) as u64
            } else {
                loc.byte_len as u64
            };
        } else if is_last && name.starts_with("norm.") {
            dense_bytes += loc.byte_len as u64;
        } else if is_last && name.starts_with("head.") {
            dense_bytes += if options.int8_lm_head {
                (loc.byte_len / 2) as u64
            } else {
                loc.byte_len as u64
            };
        } else if (is_first || is_last) && !options.host_embed && name.starts_with("embed.") {
            dense_bytes += loc.byte_len as u64;
        }
    }
    if has_mtp_tensors {
        // Reserve ~64 MiB for DSpark SWA rings and pre-allocated GPU scratch buffers.
        dense_bytes = dense_bytes.saturating_add(64 * 1024 * 1024);
    }
    dense_bytes
}

/// Computes the per-layer hybrid slot plan from checkpoint headers + live `cuMemGetInfo_v2`.
pub(super) fn plan_hybrid_slots_from_reader(
    stream: &Arc<CudaStream>,
    reader: &SafetensorsShardIndex,
    stage_start: usize,
    stage_end: usize,
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    options: Dsv41CudaOptions,
) -> HybridSlotPlan {
    let Some(m) = manifest else {
        return HybridSlotPlan::default();
    };
    let (d, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    let mut eligible: Vec<(usize, usize, usize)> = Vec::new();
    let mut total_routed_bytes = 0u64;
    for l in stage_start..stage_end {
        if let Some(spec) = m.layers.get(&l)
            && let (Some(k1), Some(k3), Some(k2)) = (
                spec.w1.t16_k_bits(),
                spec.w3.t16_k_bits(),
                spec.w2.t16_k_bits(),
            )
            && let Some(strides) = t16_expert_strides(k1, k3, k2, spec.group_shift, d, inter)
        {
            let bpe: usize = strides.iter().sum();
            let (n_exp, _) = cfg.moe_counts_for_layer(l);
            if n_exp > 1 {
                eligible.push((l, n_exp, bpe));
                total_routed_bytes += (n_exp as u64) * (bpe as u64);
            }
        }
    }
    if eligible.is_empty() || options.hybrid_moe_vram_bytes == Some(0) {
        return HybridSlotPlan::default();
    }
    if let Some(cap) = options.hybrid_expert_slots {
        let mut plan = HybridSlotPlan::default();
        if cap > 0 {
            for &(l, n_exp, _) in &eligible {
                if cap < n_exp {
                    plan.slots_by_layer.insert(l, cap);
                }
            }
        }
        return plan;
    }

    let dense_bytes = sum_stage_dense_bytes(reader, stage_start, stage_end, cfg, options);
    let (free_usize, total_usize) = stream.context().mem_get_info().unwrap_or((0, 0));
    let (free_vram, total_vram) = (free_usize as u64, total_usize as u64);
    let base_reserve = if total_vram >= LARGE_GPU_VRAM_THRESHOLD {
        AUTO_RESERVE_BYTES_LARGE_GPU
    } else {
        free_vram / 8
    };
    let reserve_bytes = base_reserve.saturating_add(options.extra_vram_reserve_bytes);
    let expert_budget = if let Some(explicit) = options.hybrid_moe_vram_bytes {
        explicit
    } else {
        let full_needed = dense_bytes
            .saturating_add(total_routed_bytes)
            .saturating_add(reserve_bytes);
        let free_88 = (free_vram / 100) * 88;
        if free_vram == 0 || full_needed <= free_88 {
            return HybridSlotPlan::default();
        }
        let free_93 = (free_vram / 100) * 93;
        free_vram
            .saturating_sub(dense_bytes)
            .saturating_sub(reserve_bytes)
            .min(
                free_93
                    .saturating_sub(dense_bytes)
                    .saturating_sub(options.extra_vram_reserve_bytes),
            )
    };

    let (plan, min_slots, max_slots, cache_bytes) =
        fill_slots_from_budget(&eligible, expert_budget);
    if !plan.slots_by_layer.is_empty() {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[dsv41-hybrid] enabled for {} T16 layers | free_vram={:.2} GiB dense={:.2} GiB reserve={:.2} GiB budget={:.2} GiB -> slots={min_slots}..{max_slots} (GPU cache={:.2} GiB, host mmap={:.2} GiB, prefetch={})",
            plan.slots_by_layer.len(),
            free_vram as f64 / GIB,
            dense_bytes as f64 / GIB,
            reserve_bytes as f64 / GIB,
            expert_budget as f64 / GIB,
            cache_bytes as f64 / GIB,
            total_routed_bytes as f64 / GIB,
            options.hybrid_prefetch,
        );
    }
    plan
}

/// Computes the per-layer hybrid slot plan for in-memory synthetic weights (`new_with_options`).
pub(super) fn plan_hybrid_slots_in_memory(
    cfg: &Dsv41Config,
    layers: &[Dsv41LayerWeights],
    options: Dsv41CudaOptions,
) -> HybridSlotPlan {
    let (d, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    let mut eligible: Vec<(usize, usize, usize)> = Vec::new();
    for lw in layers {
        if let (Some(r1), Some(r2), Some(r3)) = (
            extract_in_memory_t16(&lw.ffn.experts_w1),
            extract_in_memory_t16(&lw.ffn.experts_w2),
            extract_in_memory_t16(&lw.ffn.experts_w3),
        ) && r1.group_shift == r2.group_shift
            && r1.group_shift == r3.group_shift
            && r1.num_experts == r2.num_experts
            && r1.num_experts == r3.num_experts
            && r1.num_experts > 1
            && r1.out_dim == inter
            && r1.in_dim == d
            && r3.out_dim == inter
            && r3.in_dim == d
            && r2.out_dim == d
            && r2.in_dim == inter
            && let Some(strides) =
                t16_expert_strides(r1.k_bits, r3.k_bits, r2.k_bits, r1.group_shift, d, inter)
        {
            eligible.push((lw.layer_id, r1.num_experts, strides.iter().sum()));
        }
    }
    if eligible.is_empty() {
        return HybridSlotPlan::default();
    }
    if let Some(cap) = options.hybrid_expert_slots {
        let mut plan = HybridSlotPlan::default();
        if cap > 0 {
            for &(l, n_exp, _) in &eligible {
                if cap < n_exp {
                    plan.slots_by_layer.insert(l, cap);
                }
            }
        }
        return plan;
    }
    if let Some(budget) = options.hybrid_moe_vram_bytes
        && budget > 0
    {
        return fill_slots_from_budget(&eligible, budget).0;
    }
    HybridSlotPlan::default()
}
