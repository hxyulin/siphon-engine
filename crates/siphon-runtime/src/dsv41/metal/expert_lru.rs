//! DeepSeek-V4.1 Apple Silicon Metal GPU Expert SLRU adapter delegating SLRU/TinyLFU tracking,
//! 2-tier priority NVMe `pread` (`F_NOCACHE`) worker pools, and budget planning to
//! [`crate::moe_cache::metal`].

use std::sync::Arc;

use anyhow::{Result, bail, ensure};

use super::u16_slice_as_bytes;
use super::weights::{MetalExpertWeight, MetalSlice};
use crate::absvq::MoeMatrixFormat;
use crate::dsv41::Dsv41ExpertWeight;
use crate::dsv41::quant_manifest::Dsv41LayerQuantSpec;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::metal::device::MetalDevice;
use crate::moe_cache::metal::{
    DEFAULT_METAL_SLRU_IO_WORKERS, MetalExpertSlruPool, MetalLayerExpertSlruCache,
    MetalProjBacking, MetalProjTarget,
};
use crate::moe_cache::{
    LayerExpertQuantSpec, MoeCacheStats, MoeLayerGeometry, plan_layer_expert_slots_proportional,
};

/// Default number of concurrent NVMe `pread` worker threads shared across all layers.
pub const DEFAULT_METAL_LRU_IO_WORKERS: usize = DEFAULT_METAL_SLRU_IO_WORKERS;

/// Delegates directly to [`MetalExpertSlruPool`].
pub(super) type MetalExpertLruPool = MetalExpertSlruPool;

/// Aggregate runtime telemetry across all Metal GPU Expert LRU layers (adapter over
/// [`MoeCacheStats`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalExpertLruStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
    pub prefetch_issued: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub io_wait_ns: u64,
    pub total_slots: usize,
    pub total_experts: usize,
    pub wired_bytes: u64,
}

impl From<MoeCacheStats> for MetalExpertLruStats {
    fn from(s: MoeCacheStats) -> Self {
        Self {
            hits: s.hits,
            misses: s.misses,
            prefetch_hits: s.prefetch_hits,
            prefetch_issued: s.prefetch_launched,
            evictions: s.evictions,
            bytes_read: s.bytes_read,
            io_wait_ns: s.io_wait_ns,
            total_slots: s.total_slots,
            total_experts: s.total_experts,
            wired_bytes: s.device_cache_bytes,
        }
    }
}

impl From<MetalExpertLruStats> for MoeCacheStats {
    fn from(s: MetalExpertLruStats) -> Self {
        Self {
            num_layers: usize::from(s.total_slots > 0),
            slots_per_layer_min: s.total_slots,
            slots_per_layer_max: s.total_slots,
            total_slots: s.total_slots,
            total_experts: s.total_experts,
            total_experts_per_layer: s.total_experts,
            device_cache_bytes: s.wired_bytes,
            backing_store_bytes: 0,
            total_expert_calls: s.hits + s.misses,
            hits: s.hits,
            misses: s.misses,
            prefetch_launched: s.prefetch_issued,
            prefetch_hits: s.prefetch_hits,
            promotions: 0,
            evictions: s.evictions,
            bytes_read: s.bytes_read,
            io_wait_ns: s.io_wait_ns,
        }
    }
}

impl MetalExpertLruStats {
    /// Converts to the unified [`MoeCacheStats`] representation.
    #[must_use]
    pub fn to_moe_cache_stats(self) -> MoeCacheStats {
        MoeCacheStats::from(self)
    }

    /// Fraction of expert lookups served without a cold miss (`hits + prefetch_hits`).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    /// Formats a compact human-readable telemetry summary for `siphon bench`.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let gib_read = self.bytes_read as f64 / (1024.0 * 1024.0 * 1024.0);
        let gib_wired = self.wired_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let wait_ms = self.io_wait_ns as f64 / 1e6;
        format!(
            "Metal Expert SLRU: {}/{} slots ({gib_wired:.2} GiB wired) | hit={:.1}% ({} hits, {} pf-hits, {} misses, {} evict) | NVMe={gib_read:.2} GiB, io_wait={wait_ms:.1} ms",
            self.total_slots,
            self.total_experts,
            self.hit_rate() * 100.0,
            self.hits,
            self.prefetch_hits,
            self.misses,
            self.evictions,
        )
    }
}

/// Thin DeepSeek-V4.1 wrapper over [`MetalLayerExpertSlruCache`].
pub(super) struct MetalLayerExpertLru {
    inner: Arc<MetalLayerExpertSlruCache>,
}

impl MetalLayerExpertLru {
    #[inline]
    pub(super) fn n_slots(&self) -> usize {
        self.inner.n_slots()
    }

    pub(super) fn stats(&self) -> MetalExpertLruStats {
        MetalExpertLruStats::from(self.inner.stats())
    }

    /// Computes total byte size of 1 expert (`w1 + w2 + w3`) for a packed layer without loading it.
    pub(super) fn packed_expert_bytes(
        reader: &SafetensorsShardIndex,
        prefix: &str,
        n_experts: usize,
        spec: &Dsv41LayerQuantSpec,
    ) -> Result<usize> {
        let mut total = 0usize;
        for (proj, fmt) in [("w1", spec.w1), ("w2", spec.w2), ("w3", spec.w3)] {
            let base = format!("{prefix}.experts.{proj}");
            match fmt {
                MoeMatrixFormat::T16K2
                | MoeMatrixFormat::T16K3
                | MoeMatrixFormat::T16K4
                | MoeMatrixFormat::T16K5
                | MoeMatrixFormat::T16K6
                | MoeMatrixFormat::T16K7
                | MoeMatrixFormat::T16K8 => {
                    let wl = reader.tensor_loc(&format!("{base}.weight"))?;
                    let sl = reader.tensor_loc(&format!("{base}.scale"))?;
                    total += wl.byte_len / n_experts + sl.byte_len / n_experts;
                }
                MoeMatrixFormat::Nvfp4 => {
                    let wl = reader.tensor_loc(&format!("{base}.weight"))?;
                    let sl = reader.tensor_loc(&format!("{base}.weight_scale"))?;
                    let gl = reader.tensor_loc(&format!("{base}.weight_scale_2"))?;
                    total +=
                        wl.byte_len / n_experts + sl.byte_len / n_experts + gl.byte_len / n_experts;
                }
                other => {
                    bail!(
                        "Metal Expert LRU supports packed T16/NVFP4 slabs (got {other:?} on {base})"
                    );
                }
            }
        }
        Ok(total)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "constructs wired GPU slot buffers and NVMe pread backing for w1/w2/w3"
    )]
    pub(super) fn from_packed_reader(
        dev: &MetalDevice,
        pool: Arc<MetalExpertLruPool>,
        reader: &SafetensorsShardIndex,
        prefix: &str,
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        spec: &Dsv41LayerQuantSpec,
        prefetch_enabled: bool,
    ) -> Result<(
        Arc<Self>,
        MetalExpertWeight,
        MetalExpertWeight,
        MetalExpertWeight,
    )> {
        ensure!(
            n_slots > 0 && n_slots <= n_experts,
            "invalid Metal Expert LRU slot count {n_slots} for {n_experts} experts (layer {layer_id})"
        );
        let (t1, w1) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w1",
            spec.w1,
            spec.effective_group_shift(spec.w1),
            n_experts,
            n_slots,
        )?;
        let (t2, w2) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w2",
            spec.w2,
            spec.effective_group_shift(spec.w2),
            n_experts,
            n_slots,
        )?;
        let (t3, w3) = build_disk_proj(
            dev,
            &pool,
            reader,
            prefix,
            "w3",
            spec.w3,
            spec.effective_group_shift(spec.w3),
            n_experts,
            n_slots,
        )?;
        let inner = MetalLayerExpertSlruCache::new(
            layer_id,
            n_experts,
            n_slots,
            prefetch_enabled,
            pool,
            t1,
            t2,
            t3,
        );
        Ok((Arc::new(Self { inner }), w1, w2, w3))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "constructs wired GPU slot buffers and memory backing for w1/w2/w3"
    )]
    pub(super) fn from_host_weights(
        dev: &MetalDevice,
        pool: Arc<MetalExpertLruPool>,
        layer_id: usize,
        n_experts: usize,
        n_slots: usize,
        w1_h: &Dsv41ExpertWeight,
        w2_h: &Dsv41ExpertWeight,
        w3_h: &Dsv41ExpertWeight,
        prefetch_enabled: bool,
    ) -> Result<(
        Arc<Self>,
        MetalExpertWeight,
        MetalExpertWeight,
        MetalExpertWeight,
    )> {
        ensure!(
            n_slots > 0 && n_slots <= n_experts,
            "invalid Metal Expert LRU slot count {n_slots} for {n_experts} experts (layer {layer_id})"
        );
        let (t1, w1) = build_mem_proj(dev, w1_h, n_experts, n_slots)?;
        let (t2, w2) = build_mem_proj(dev, w2_h, n_experts, n_slots)?;
        let (t3, w3) = build_mem_proj(dev, w3_h, n_experts, n_slots)?;
        let inner = MetalLayerExpertSlruCache::new(
            layer_id,
            n_experts,
            n_slots,
            prefetch_enabled,
            pool,
            t1,
            t2,
            t3,
        );
        Ok((Arc::new(Self { inner }), w1, w2, w3))
    }

    pub(super) fn resolve_and_remap_topk_ids(
        self: &Arc<Self>,
        topk_ids: &mut [u32],
        next_lru: Option<&Arc<Self>>,
    ) -> Result<()> {
        self.inner
            .resolve_and_remap_topk_ids(topk_ids, next_lru.map(|n| &n.inner))
    }

    pub(super) fn prefetch_recent(self: &Arc<Self>) {
        self.inner.prefetch_recent();
    }
}

/// Returns total host payload bytes of one [`Dsv41ExpertWeight`] slab (for test slot planning).
pub(super) fn host_expert_weight_bytes(w: &Dsv41ExpertWeight) -> usize {
    match w {
        Dsv41ExpertWeight::T16K2 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K3 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K4 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K5 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K6 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K7 { codes, scales, .. }
        | Dsv41ExpertWeight::T16K8 { codes, scales, .. } => {
            codes.len() + scales.len() * size_of::<u16>()
        }
        Dsv41ExpertWeight::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            ..
        } => weight.len() + weight_scale.len() + weight_scale_2.len() * size_of::<f32>(),
        _ => 0,
    }
}

/// Delegates to [`plan_layer_expert_slots_proportional`].
pub(super) fn plan_layer_slots(
    layer_expert_bytes: &[usize],
    layer_n_experts: &[usize],
    top_k: usize,
    budget_bytes: Option<u64>,
    slots_override: Option<usize>,
) -> Vec<usize> {
    let specs: Vec<LayerExpertQuantSpec> = layer_expert_bytes
        .iter()
        .zip(layer_n_experts)
        .enumerate()
        .map(
            |(layer_id, (&bytes_per_expert, &num_experts))| LayerExpertQuantSpec {
                layer_id,
                geometry: MoeLayerGeometry {
                    num_experts,
                    hidden: 0,
                    inter: 0,
                },
                top_k,
                bytes_per_expert,
            },
        )
        .collect();
    plan_layer_expert_slots_proportional(budget_bytes, slots_override, &specs)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "builds one disk-backed T16 or NVFP4 projection with wired Metal slot buffers"
)]
fn build_disk_proj(
    dev: &MetalDevice,
    pool: &MetalExpertLruPool,
    reader: &SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    fmt: MoeMatrixFormat,
    group_shift: u32,
    n_experts: usize,
    n_slots: usize,
) -> Result<(MetalProjTarget, MetalExpertWeight)> {
    let base = format!("{prefix}.experts.{proj}");
    match fmt {
        MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
            let k_bits = fmt.t16_k_bits().expect("t16 format");
            let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
            let s_loc = reader.tensor_loc(&format!("{base}.scale"))?;
            ensure!(
                w_loc.byte_len.is_multiple_of(n_experts)
                    && s_loc.byte_len.is_multiple_of(n_experts),
                "packed slab {base} not divisible by n_experts={n_experts}"
            );
            let codes_stride = w_loc.byte_len / n_experts;
            let scales_stride = s_loc.byte_len / n_experts;
            let is_ue4m4 = s_loc.dtype == "U8";
            let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
            let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
            let backing = MetalProjBacking::Disk {
                codes_file: pool.open_shard(&w_loc.shard_path)?,
                codes_base_off: w_loc.abs_offset,
                codes_stride,
                scales_file: pool.open_shard(&s_loc.shard_path)?,
                scales_base_off: s_loc.abs_offset,
                scales_stride,
                gs2_file: None,
                gs2_base_off: 0,
                gs2_stride: 0,
            };
            let group_shift_flags = if is_ue4m4 {
                group_shift | siphon_kernels::T16_SCALE_UE4M4_FLAG
            } else {
                group_shift
            };
            let view = MetalExpertWeight::T16 {
                k_bits,
                codes: MetalSlice {
                    buf: Arc::clone(&codes_buf),
                    offset: 0,
                    len: codes_buf.len(),
                },
                scales: MetalSlice {
                    buf: Arc::clone(&scales_buf),
                    offset: 0,
                    len: scales_buf.len(),
                },
                group_shift: group_shift_flags,
            };
            let target = MetalProjTarget::new(
                backing,
                codes_buf,
                codes_stride,
                scales_buf,
                scales_stride,
                None,
            );
            Ok((target, view))
        }
        MoeMatrixFormat::Nvfp4 => {
            let w_loc = reader.tensor_loc(&format!("{base}.weight"))?;
            let s_loc = reader.tensor_loc(&format!("{base}.weight_scale"))?;
            let g_loc = reader.tensor_loc(&format!("{base}.weight_scale_2"))?;
            let codes_stride = w_loc.byte_len / n_experts;
            let scales_stride = s_loc.byte_len / n_experts;
            let gs2_stride = g_loc.byte_len / n_experts;
            ensure!(
                g_loc.dtype == "F32",
                "NVFP4 LRU expects F32 weight_scale_2 for {base} (got {})",
                g_loc.dtype
            );
            let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
            let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
            let gs2_buf = Arc::new(dev.alloc_buffer(n_slots * gs2_stride)?);
            let backing = MetalProjBacking::Disk {
                codes_file: pool.open_shard(&w_loc.shard_path)?,
                codes_base_off: w_loc.abs_offset,
                codes_stride,
                scales_file: pool.open_shard(&s_loc.shard_path)?,
                scales_base_off: s_loc.abs_offset,
                scales_stride,
                gs2_file: Some(pool.open_shard(&g_loc.shard_path)?),
                gs2_base_off: g_loc.abs_offset,
                gs2_stride,
            };
            let view = MetalExpertWeight::Nvfp4Pe {
                weight: MetalSlice {
                    buf: Arc::clone(&codes_buf),
                    offset: 0,
                    len: codes_buf.len(),
                },
                scale: MetalSlice {
                    buf: Arc::clone(&scales_buf),
                    offset: 0,
                    len: scales_buf.len(),
                },
                gs2: MetalSlice {
                    buf: Arc::clone(&gs2_buf),
                    offset: 0,
                    len: gs2_buf.len(),
                },
            };
            let target = MetalProjTarget::new(
                backing,
                codes_buf,
                codes_stride,
                scales_buf,
                scales_stride,
                Some((gs2_buf, gs2_stride)),
            );
            Ok((target, view))
        }
        other => bail!("Metal Expert LRU does not support {other:?} on {base}"),
    }
}

fn build_mem_proj(
    dev: &MetalDevice,
    w: &Dsv41ExpertWeight,
    n_experts: usize,
    n_slots: usize,
) -> Result<(MetalProjTarget, MetalExpertWeight)> {
    let (k_bits, codes, scales, group_shift) = match w {
        Dsv41ExpertWeight::T16K2 {
            codes,
            scales,
            group_shift,
            ..
        } => (2, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K3 {
            codes,
            scales,
            group_shift,
            ..
        } => (3, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K4 {
            codes,
            scales,
            group_shift,
            ..
        } => (4, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K5 {
            codes,
            scales,
            group_shift,
            ..
        } => (5, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K6 {
            codes,
            scales,
            group_shift,
            ..
        } => (6, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K7 {
            codes,
            scales,
            group_shift,
            ..
        } => (7, codes, scales, *group_shift),
        Dsv41ExpertWeight::T16K8 {
            codes,
            scales,
            group_shift,
            ..
        } => (8, codes, scales, *group_shift),
        _ => bail!("in-memory Metal Expert LRU test backing currently supports T16 weights"),
    };
    let codes_bytes: Arc<[u8]> = Arc::from(codes.as_slice());
    let scales_bytes: Arc<[u8]> = Arc::from(u16_slice_as_bytes(scales));
    let codes_stride = codes_bytes.len() / n_experts;
    let scales_stride = scales_bytes.len() / n_experts;
    let codes_buf = Arc::new(dev.alloc_buffer(n_slots * codes_stride)?);
    let scales_buf = Arc::new(dev.alloc_buffer(n_slots * scales_stride)?);
    let view = MetalExpertWeight::T16 {
        k_bits,
        codes: MetalSlice {
            buf: Arc::clone(&codes_buf),
            offset: 0,
            len: codes_buf.len(),
        },
        scales: MetalSlice {
            buf: Arc::clone(&scales_buf),
            offset: 0,
            len: scales_buf.len(),
        },
        group_shift,
    };
    let target = MetalProjTarget::new(
        MetalProjBacking::Memory {
            codes: codes_bytes,
            codes_stride,
            scales: scales_bytes,
            scales_stride,
            gs2: None,
            gs2_stride: 0,
        },
        codes_buf,
        codes_stride,
        scales_buf,
        scales_stride,
        None,
    );
    Ok((target, view))
}
