//! Shared per-layer execution planning, slot-slice unpacking, per-slot KV storage,
//! device-resident LoRA state, and fused post-norm planning across decoder backends.

use std::{collections::BTreeMap, ops::Range};

use anyhow::{Context as _, Result, bail};
#[cfg(test)]
use siphon::NormKind;
use siphon::{
    DecoderArchSpec, DecoderKvMode, MixerSpec, NormSpec, PosEncSpec, QkNormSpec, SWA_RING_EXTRA,
};

use super::{
    DecoderKvAddressing, MAX_DECODER_LOGIT_ROWS, StageRange,
    common::{AttnGeom, KvSizing, Mamba2Geom, is_full_rope, is_layer_nvfp4_kv},
    driver::{DriverCaps, KernelId},
    is_plus_one_norm,
};
use crate::{
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{GenericLayerWeights, GenericMixerWeights, LayerKvCache},
    lora::{LoraAdapter, LoraTargetModule, active_mask_runs},
    weight_loader::DeviceAllocator,
};

// ============================================================================
// Stack-allocated KV Slot Slice Unpacking
// ============================================================================

/// One unpacked slot-addressing slice from [`DecoderKvAddressing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct KvSlotSlice {
    pub slot: usize,
    pub pos0: usize,
    pub global_base: usize,
    pub global_limit: usize,
    pub row_idx: usize,
}

/// Inline stack-allocated unpacking of [`DecoderKvAddressing`] into `1..=MAX_DECODER_LOGIT_ROWS`
/// uniform [`KvSlotSlice`] descriptors (zero heap allocation on hot decode/prefill).
#[derive(Clone, Copy, Debug)]
pub(super) struct KvSlotSlices {
    buf: [KvSlotSlice; MAX_DECODER_LOGIT_ROWS],
    len: usize,
    pub rows_per_slice: usize,
}

impl KvSlotSlices {
    /// Unpacks `kv_mode` for a chunk of `n_toks` tokens.
    #[inline]
    #[must_use]
    pub(super) fn from_addressing(kv_mode: DecoderKvAddressing<'_>, n_toks: usize) -> Self {
        let mut buf = [KvSlotSlice::default(); MAX_DECODER_LOGIT_ROWS];
        let (len, rows_per_slice) = match kv_mode {
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => {
                buf[0] = KvSlotSlice {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                    row_idx: 0,
                };
                (1, n_toks)
            }
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => {
                for (i, &slot) in slots.iter().enumerate() {
                    buf[i] = KvSlotSlice {
                        slot,
                        pos0: positions[i],
                        global_base: global_bases[i],
                        global_limit: global_limits[i],
                        row_idx: i,
                    };
                }
                (slots.len(), 1)
            }
        };
        Self {
            buf,
            len,
            rows_per_slice,
        }
    }

    /// Returns the active slot slices.
    #[inline]
    #[must_use]
    pub(super) fn as_slice(&self) -> &[KvSlotSlice] {
        &self.buf[..self.len]
    }
}

/// Maps the token positions `positions` to KV cache rows. A ring gives two row ranges when it wraps.
fn kv_row_spans(positions: Range<usize>, kv_cap: usize, is_ring: bool) -> [Range<usize>; 2] {
    if !is_ring || positions.is_empty() {
        return [positions, 0..0];
    }
    if positions.len() >= kv_cap {
        return [0..kv_cap, 0..0];
    }
    let start = positions.start % kv_cap;
    let end = start + positions.len();
    [start..end.min(kv_cap), 0..end.saturating_sub(kv_cap)]
}

/// KV cache rows that the host GQA fallback copies for one chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HostKvRows {
    /// Older rows that host attention reads.
    pub read: [Range<usize>; 2],
    /// New rows of the chunk.
    pub write: [Range<usize>; 2],
}

/// Selects the KV rows to copy for the chunk `positions`. Unused capacity is never copied, and
/// GPU attention (`host_attn == false`) reads the older rows in place.
pub(super) fn host_kv_rows(
    positions: Range<usize>,
    window: usize,
    host_attn: bool,
    kv_cap: usize,
    is_ring: bool,
) -> HostKvRows {
    let pos0 = positions.start;
    let oldest = if !host_attn {
        pos0
    } else if window > 0 {
        (pos0 + 1).saturating_sub(window)
    } else {
        0
    };
    HostKvRows {
        read: kv_row_spans(oldest..pos0, kv_cap, is_ring),
        write: kv_row_spans(positions, kv_cap, is_ring),
    }
}

/// Resolves `(k_buf, v_buf, kv_base_bytes, kv_cap, is_ring)` for a BF16 monolithic
/// [`LayerKvCache`] (`SwaBf16` or `GlobalBf16`) given a slot slice and KV width.
#[inline]
pub(super) fn resolve_monolithic_bf16_kv_mut<B>(
    cache: &mut LayerKvCache<B>,
    slice: KvSlotSlice,
    rows_per_slice: usize,
    swa_ring_cap: usize,
    kv_w: usize,
) -> (&mut B, &mut B, usize, usize, bool) {
    match cache {
        LayerKvCache::SwaBf16 { k, v } => (
            k,
            v,
            slice.slot * swa_ring_cap * kv_w * 2,
            swa_ring_cap,
            true,
        ),
        LayerKvCache::GlobalBf16 { k, v } => (
            k,
            v,
            slice.global_base * kv_w * 2,
            slice.global_limit.max(slice.pos0 + rows_per_slice),
            false,
        ),
        _ => unreachable!("BF16 monolithic KV cache expected"),
    }
}

// ============================================================================
// Per-Slot KV Cache Storage (Shared by Vulkan & ROCm Backends)
// ============================================================================

/// Per-layer KV and recurrent-state storage where per-slot SWA rings and Mamba-2 states live in
/// separate per-slot device buffers (avoiding storage-buffer offset alignment limits on Vulkan
/// and simplifying per-slot HIP Graph pointers on ROCm).
pub(super) enum PerSlotLayerKv<B> {
    None,
    SwaBf16(Vec<(B, B)>),
    GlobalBf16 {
        k: B,
        v: B,
    },
    GlobalNvfp4 {
        k_u8: B,
        k_sc: B,
        v_u8: B,
        v_sc: B,
    },
    Mamba2State {
        slots: Vec<(B, B)>,
        conv_slot_bytes: usize,
        ssm_slot_bytes: usize,
    },
}

/// Allocates [`PerSlotLayerKv`] caches for `stage.start_layer..stage.end_layer`.
#[expect(
    clippy::too_many_arguments,
    reason = "parameterizes per-slot SWA/Mamba2 and global BF16/NVFP4 KV allocation across Vulkan and ROCm"
)]
pub(super) fn allocate_per_slot_layer_kv<A: DeviceAllocator>(
    spec: &DecoderArchSpec,
    alloc: &A,
    sizing: KvSizing,
    global_kv_tokens: usize,
    max_batch: usize,
    requested_kv: DecoderKvMode,
    allow_nvfp4_kv: bool,
    stage: StageRange,
    backend_name: &str,
) -> Result<Vec<PerSlotLayerKv<A::Buf>>> {
    let mut kv_caches = Vec::with_capacity(stage.len());
    for lspec in &spec.layers[stage.start_layer..stage.end_layer] {
        match lspec.mixer {
            MixerSpec::None => {
                kv_caches.push(PerSlotLayerKv::None);
            }
            MixerSpec::GqaAttn {
                n_kv,
                head_dim,
                window,
                ..
            } => {
                let kv_w = n_kv * head_dim;
                if let Some(w) = window {
                    let ring_cap = sizing.swa_ring_cap.max(w + SWA_RING_EXTRA);
                    let bytes = ring_cap * kv_w * 2;
                    let mut slots = Vec::with_capacity(max_batch);
                    for _ in 0..max_batch {
                        slots.push((alloc.alloc_zeros(bytes)?, alloc.alloc_zeros(bytes)?));
                    }
                    kv_caches.push(PerSlotLayerKv::SwaBf16(slots));
                } else if allow_nvfp4_kv && is_layer_nvfp4_kv(&lspec.mixer, requested_kv) {
                    let q_bytes = global_kv_tokens * n_kv * (head_dim / 2);
                    let s_bytes = global_kv_tokens * n_kv * (head_dim / 16);
                    kv_caches.push(PerSlotLayerKv::GlobalNvfp4 {
                        k_u8: alloc.alloc_zeros(q_bytes)?,
                        k_sc: alloc.alloc_zeros(s_bytes)?,
                        v_u8: alloc.alloc_zeros(q_bytes)?,
                        v_sc: alloc.alloc_zeros(s_bytes)?,
                    });
                } else {
                    let bytes = global_kv_tokens * kv_w * 2;
                    kv_caches.push(PerSlotLayerKv::GlobalBf16 {
                        k: alloc.alloc_zeros(bytes)?,
                        v: alloc.alloc_zeros(bytes)?,
                    });
                }
            }
            MixerSpec::Mamba2 {
                num_heads,
                head_dim,
                ssm_state_size,
                n_groups,
                conv_kernel,
                ..
            } => {
                let mg =
                    Mamba2Geom::new(num_heads, head_dim, ssm_state_size, n_groups, conv_kernel);
                let conv_slot_bytes = mg.conv_slot_bytes.max(4);
                let ssm_slot_bytes = mg.ssm_slot_bytes.max(4);
                let mut slots = Vec::with_capacity(max_batch);
                for _ in 0..max_batch {
                    slots.push((
                        alloc.alloc_zeros(conv_slot_bytes)?,
                        alloc.alloc_zeros(ssm_slot_bytes)?,
                    ));
                }
                kv_caches.push(PerSlotLayerKv::Mamba2State {
                    slots,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                });
            }
            ref other => bail!("{backend_name} does not support mixer {other:?}"),
        }
    }
    Ok(kv_caches)
}

/// Returns `(num_swa_layers, swa_slot_bytes)` for [`PerSlotLayerKv`] prefix snapshots.
#[must_use]
pub(super) fn per_slot_swa_snapshot_layout<B>(
    kv_caches: &[PerSlotLayerKv<B>],
    swa_slot_bytes: usize,
) -> (usize, usize) {
    let swa_layers = kv_caches
        .iter()
        .filter(|c| matches!(c, PerSlotLayerKv::SwaBf16(_)))
        .count();
    (swa_layers, swa_slot_bytes)
}

/// Returns per-Mamba-2-layer `(conv_slot_bytes, ssm_slot_bytes)` for [`PerSlotLayerKv`] snapshots.
#[must_use]
pub(super) fn per_slot_mamba_snapshot_layout<B>(
    kv_caches: &[PerSlotLayerKv<B>],
) -> Vec<(usize, usize)> {
    kv_caches
        .iter()
        .filter_map(|c| match c {
            PerSlotLayerKv::Mamba2State {
                conv_slot_bytes,
                ssm_slot_bytes,
                ..
            } => Some((*conv_slot_bytes, *ssm_slot_bytes)),
            _ => None,
        })
        .collect()
}

/// Copies `slot`'s SWA and Mamba-2 buffers from [`PerSlotLayerKv`] into `snap`.
pub(super) fn copy_per_slot_kv_snapshot_to_host<B, E, F>(
    kv_caches: &[PerSlotLayerKv<B>],
    swa_slot_bytes: usize,
    slot: usize,
    snap: &mut SwaPrefixSnapshot,
    mut copy_from_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&B, usize, &mut [u8]) -> std::result::Result<(), E>,
{
    let mut swa_idx = 0usize;
    let mut mamba_idx = 0usize;
    for cache in kv_caches {
        match cache {
            PerSlotLayerKv::SwaBf16(slots_kv) => {
                let (k, v) = &slots_kv[slot];
                copy_from_dev(k, swa_slot_bytes, &mut snap.swa_k[swa_idx])?;
                copy_from_dev(v, swa_slot_bytes, &mut snap.swa_v[swa_idx])?;
                swa_idx += 1;
            }
            PerSlotLayerKv::Mamba2State {
                slots,
                conv_slot_bytes,
                ssm_slot_bytes,
            } => {
                let (conv, ssm) = &slots[slot];
                copy_from_dev(conv, *conv_slot_bytes, &mut snap.mamba_conv[mamba_idx])?;
                copy_from_dev(ssm, *ssm_slot_bytes, &mut snap.mamba_ssm[mamba_idx])?;
                mamba_idx += 1;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Restores `slot`'s SWA and Mamba-2 buffers from `snap` into [`PerSlotLayerKv`].
pub(super) fn restore_per_slot_kv_snapshot_from_host<B, E, F>(
    kv_caches: &mut [PerSlotLayerKv<B>],
    swa_slot_bytes: usize,
    slot: usize,
    snap: &SwaPrefixSnapshot,
    mut copy_to_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&[u8], &mut B) -> std::result::Result<(), E>,
{
    let mut swa_idx = 0usize;
    let mut mamba_idx = 0usize;
    for cache in kv_caches {
        match cache {
            PerSlotLayerKv::SwaBf16(slots_kv) => {
                let (k, v) = &mut slots_kv[slot];
                copy_to_dev(&snap.swa_k[swa_idx][..swa_slot_bytes], k)?;
                copy_to_dev(&snap.swa_v[swa_idx][..swa_slot_bytes], v)?;
                swa_idx += 1;
            }
            PerSlotLayerKv::Mamba2State {
                slots,
                conv_slot_bytes,
                ssm_slot_bytes,
            } => {
                let (conv, ssm) = &mut slots[slot];
                copy_to_dev(&snap.mamba_conv[mamba_idx][..*conv_slot_bytes], conv)?;
                copy_to_dev(&snap.mamba_ssm[mamba_idx][..*ssm_slot_bytes], ssm)?;
                mamba_idx += 1;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Global KV buffers of [`PerSlotLayerKv`] in layer order, each with its bytes per token position.
pub(super) fn per_slot_global_kv_planes<'a, B>(
    layers: &[siphon::LayerSpec],
    kv_caches: &'a mut [PerSlotLayerKv<B>],
) -> Option<Vec<(&'a mut B, usize)>> {
    let mut planes = Vec::new();
    for (layer, cache) in layers.iter().zip(kv_caches) {
        match (&layer.mixer, cache) {
            (
                _,
                PerSlotLayerKv::None
                | PerSlotLayerKv::SwaBf16(_)
                | PerSlotLayerKv::Mamba2State { .. },
            ) => {}
            (MixerSpec::GqaAttn { n_kv, head_dim, .. }, PerSlotLayerKv::GlobalBf16 { k, v }) => {
                let row = n_kv * head_dim * 2;
                planes.extend([(k, row), (v, row)]);
            }
            (
                MixerSpec::GqaAttn { n_kv, .. },
                PerSlotLayerKv::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                },
            ) => {
                let (data, scales) = (n_kv * 64, n_kv * 8);
                planes.extend([(k_u8, data), (k_sc, scales), (v_u8, data), (v_sc, scales)]);
            }
            _ => return None,
        }
    }
    Some(planes)
}

// ============================================================================
// Host QK-Norm Shadow Weights (Shared by Vulkan & ROCm Backends)
// ============================================================================

/// Small host-side copy of per-layer `q_norm`/`k_norm` BF16 weights (`head_dim * 2` bytes each)
/// for host-fallback `apply_rope_and_kv_append_host` when device weights reside in VRAM.
pub(super) struct HostQkNorms {
    pub q: Option<Vec<u8>>,
    pub k: Option<Vec<u8>>,
}

/// Downloads per-layer `q_norm`/`k_norm` BF16 weights from device buffers into host memory.
pub(super) fn download_host_qk_norms<B, E, F>(
    layers: &[GenericLayerWeights<B>],
    mut download: F,
) -> std::result::Result<Vec<HostQkNorms>, E>
where
    F: FnMut(&B) -> std::result::Result<Vec<u8>, E>,
{
    let mut out = Vec::with_capacity(layers.len());
    for lw in layers {
        if let GenericMixerWeights::GqaAttn(aw) = &lw.mixer {
            let q = aw.q_norm.as_ref().map(&mut download).transpose()?;
            let k = aw.k_norm.as_ref().map(&mut download).transpose()?;
            out.push(HostQkNorms { q, k });
        } else {
            out.push(HostQkNorms { q: None, k: None });
        }
    }
    Ok(out)
}

// ============================================================================
// Device-Resident LoRA State (Shared by CUDA & Metal Backends)
// ============================================================================

/// One device-resident padded-BF16 LoRA `(A, B * scale)` pair.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA and Metal backends")
)]
pub(super) struct DeviceLoraPair<B> {
    pub a: B,
    pub b_scaled: B,
    pub in_features: usize,
    pub out_features: usize,
    pub padded_rank: usize,
    pub scale: f32,
}

/// Device-resident LoRA adapter weights and reusable `(mid, delta)` BF16 scratch buffers.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA and Metal backends")
)]
pub(super) struct DeviceLoraState<B> {
    pub pairs: BTreeMap<(usize, LoraTargetModule), DeviceLoraPair<B>>,
    pub mid: B,
    pub delta: B,
    pub total_bytes: usize,
}

#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA and Metal backends")
)]
impl<B> DeviceLoraState<B> {
    /// Uploads all stage-local dense decoder LoRA pairs onto `alloc` and allocates scratch buffers.
    pub(super) fn from_adapter<A: DeviceAllocator<Buf = B>>(
        alloc: &A,
        adapter: &LoraAdapter,
        stage: StageRange,
        max_chunk: usize,
    ) -> Result<Self> {
        let mut pairs = BTreeMap::new();
        let mut max_padded_rank = 0usize;
        let mut max_out_dim = 0usize;
        let mut weight_bytes = 0usize;

        for ((layer, module), pair) in &adapter.layers {
            if *layer < stage.start_layer || *layer >= stage.end_layer {
                continue;
            }
            if !matches!(
                module,
                LoraTargetModule::QProj
                    | LoraTargetModule::KProj
                    | LoraTargetModule::VProj
                    | LoraTargetModule::OProj
                    | LoraTargetModule::GateProj
                    | LoraTargetModule::UpProj
                    | LoraTargetModule::DownProj
            ) {
                continue;
            }
            let (padded_rank, a_bytes, b_bytes) = pair.to_padded_bf16_bytes(32);
            let a = alloc.upload_bytes(&a_bytes)?;
            let b_scaled = alloc.upload_bytes(&b_bytes)?;
            weight_bytes += a_bytes.len() + b_bytes.len();
            max_padded_rank = max_padded_rank.max(padded_rank);
            max_out_dim = max_out_dim.max(pair.out_features);
            pairs.insert(
                (*layer, module.clone()),
                DeviceLoraPair {
                    a,
                    b_scaled,
                    in_features: pair.in_features,
                    out_features: pair.out_features,
                    padded_rank,
                    scale: pair.scale,
                },
            );
        }

        let mid_bytes = (max_chunk * max_padded_rank * 2).max(16);
        let delta_bytes = (max_chunk * max_out_dim * 2).max(16);
        let mid = alloc.alloc_zeros(mid_bytes)?;
        let delta = alloc.alloc_zeros(delta_bytes)?;
        Ok(Self {
            pairs,
            mid,
            delta,
            total_bytes: weight_bytes + mid_bytes + delta_bytes,
        })
    }

    #[inline]
    #[must_use]
    pub(super) fn has_module(&self, layer: usize, module: &LoraTargetModule) -> bool {
        self.pairs.contains_key(&(layer, module.clone()))
    }

    #[inline]
    #[must_use]
    pub(super) fn has_gate_or_up(&self, layer: usize) -> bool {
        self.has_module(layer, &LoraTargetModule::GateProj)
            || self.has_module(layer, &LoraTargetModule::UpProj)
    }

    /// Resolves `(pair, active_runs)` for `(layer, module)`, returning `None` when the LoRA
    /// delta is absent, zero-scaled, empty, or masked out for every token in the chunk.
    #[must_use]
    pub(super) fn active_pair_and_runs(
        &self,
        layer: usize,
        module: &LoraTargetModule,
        n_toks: usize,
        mask: Option<&[bool]>,
    ) -> Option<(&DeviceLoraPair<B>, Vec<Range<usize>>)> {
        let pair = self.pairs.get(&(layer, module.clone()))?;
        if n_toks == 0 || pair.scale == 0.0 {
            return None;
        }
        let runs = active_mask_runs(n_toks, mask);
        (!runs.is_empty()).then_some((pair, runs))
    }
}

// ============================================================================
// GPU QK-Norm Eligibility & Post-Norm Fusion Planning
// ============================================================================

/// Returns `true` when GPU BF16 GQA attention kernels support `g` on `caps`.
#[inline]
#[must_use]
pub(super) fn can_use_gpu_attn(caps: &DriverCaps, g: AttnGeom) -> bool {
    if caps.gpu_attn_exact_128 {
        g.head_dim == 128 && (g.n_q / g.n_kv) <= 16
    } else {
        g.head_dim > 0 && g.head_dim <= caps.max_gpu_attn_head_dim
    }
}

/// Returns `true` when single-slot GPU QK-norm + RoPE + KV-append kernels support `g` on `caps`.
///
/// The weighted kernel always rotates, so weighted QK-norm without `RoPE` stays on the host.
/// Its weights already include the `+1` of [`siphon::NormKind::OnePlusW`].
#[inline]
#[must_use]
pub(super) fn can_use_gpu_qk(
    caps: &DriverCaps,
    has_kernel: &impl Fn(KernelId) -> bool,
    g: AttnGeom,
    pos_enc: &PosEncSpec,
) -> bool {
    if caps.gpu_attn_exact_128 && g.head_dim != 128 {
        return false;
    }
    if g.head_dim == 0 || !g.head_dim.is_multiple_of(2) || g.head_dim > caps.max_gpu_attn_head_dim {
        return false;
    }
    let has_weighted_qk = caps.gpu_weighted_qk_norm && has_kernel(KernelId::DflashQkNormRopeKv);
    let has_plain_rope = has_kernel(KernelId::RopeKvBf16);
    let rope_ok = matches!(pos_enc, PosEncSpec::None) || is_full_rope(pos_enc);
    match g.qk_norm {
        QkNormSpec::Weightless { .. } => rope_ok,
        QkNormSpec::RmsNorm { .. } => has_weighted_qk && is_full_rope(pos_enc),
        QkNormSpec::None => {
            (has_plain_rope && is_full_rope(pos_enc))
                || (caps.allow_none_global_nope_qk
                    && matches!(pos_enc, PosEncSpec::None)
                    && g.window == 0)
        }
        QkNormSpec::L2Clip { .. } => false,
    }
}

/// Returns `true` when indirect batched GPU QK-norm + RoPE + KV-append kernels support `g` on
/// `caps` (used by `GraphMode::BatchedDevicePos` and single-launch batched SWA decode).
#[inline]
#[must_use]
pub(super) fn can_use_gpu_qk_batched(
    caps: &DriverCaps,
    has_kernel: &impl Fn(KernelId) -> bool,
    g: AttnGeom,
    pos_enc: &PosEncSpec,
) -> bool {
    if !can_use_gpu_attn(caps, g) || !g.head_dim.is_multiple_of(2) {
        return false;
    }
    let rope_ok = matches!(pos_enc, PosEncSpec::None) || is_full_rope(pos_enc);
    match g.qk_norm {
        QkNormSpec::Weightless { .. } => rope_ok && has_kernel(KernelId::QkNormRopeKvBf16Batched),
        QkNormSpec::RmsNorm { .. } => {
            caps.gpu_weighted_qk_norm
                && is_full_rope(pos_enc)
                && has_kernel(KernelId::WeightedQkNormRopeKvBf16Batched)
        }
        QkNormSpec::None => is_full_rope(pos_enc) && has_kernel(KernelId::RopeKvBf16Batched),
        QkNormSpec::L2Clip { .. } => false,
    }
}

/// How one GQA layer appends to the KV cache and runs attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GqaPath {
    /// GPU kernels for one slot.
    GpuSingle,
    /// GPU kernels for several slots, in one launch or one slot at a time.
    GpuBatched,
    /// QK-norm, `RoPE` and the KV append on the host. Attention runs there too unless `gpu_attn`.
    Host { gpu_attn: bool },
}

/// Selects the [`GqaPath`] of a layer with geometry `g` on a driver with `caps`.
pub(super) fn plan_gqa_path(
    caps: &DriverCaps,
    has_kernel: impl Fn(KernelId) -> bool,
    g: AttnGeom,
    pos_enc: &PosEncSpec,
    kv_mode: DecoderKvAddressing<'_>,
    has_nvfp4_kv: bool,
) -> GqaPath {
    let row_bytes = g.n_kv * g.head_dim * 2;
    let base_ok = |base: usize| g.window > 0 || caps.is_storage_offset_aligned(base * row_bytes);
    let all_aligned = match kv_mode {
        DecoderKvAddressing::SingleSlot { global_base, .. } => base_ok(global_base),
        DecoderKvAddressing::BatchedSlots { global_bases, .. } => {
            !global_bases.is_empty() && global_bases.iter().copied().all(base_ok)
        }
    };
    let gpu_attn = all_aligned && can_use_gpu_attn(caps, g);
    let gpu_qk = can_use_gpu_qk(caps, &has_kernel, g, pos_enc);
    if !(gpu_attn && gpu_qk) {
        return GqaPath::Host { gpu_attn };
    }
    match kv_mode {
        DecoderKvAddressing::SingleSlot { .. } => GqaPath::GpuSingle,
        DecoderKvAddressing::BatchedSlots { global_bases, .. } => {
            let batched_kernels = can_use_gpu_qk_batched(caps, &has_kernel, g, pos_enc)
                || (has_nvfp4_kv && has_kernel(KernelId::QkNormKvNvfp4Batched));
            let slots_ok = global_bases.iter().all(|&b| base_ok(b))
                && caps.is_storage_offset_aligned(g.n_q * g.head_dim * 2)
                && caps.is_storage_offset_aligned(row_bytes);
            if batched_kernels || slots_ok {
                GqaPath::GpuBatched
            } else {
                GqaPath::Host { gpu_attn }
            }
        }
    }
}

/// Execution plan for post-mixer norm + residual add + optional pre-FFN norm.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA, ROCm, and Metal backends")
)]
pub(super) enum PostMixerNormPlan<'a, B> {
    /// Fused `post_norm_add_rmsnorm` kernel (both norms are `(1 + w)` RMSNorms and FFN is present).
    FusedPlusOne {
        post_eps: f32,
        post_w: &'a B,
        pre_ffn_eps: f32,
        pre_ffn_w: &'a B,
    },
    /// Separate post-mixer norm (if any) + residual add + optional pre-FFN norm.
    Separate {
        post: Option<(NormSpec, &'a B)>,
        pre_ffn: Option<(NormSpec, &'a B)>,
    },
}

/// Resolves the post-mixer norm + residual + pre-FFN norm plan for `local_l`.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA, ROCm, and Metal backends")
)]
pub(super) fn plan_post_mixer_norm<'a, B>(
    spec: &DecoderArchSpec,
    stage: StageRange,
    layers: &'a [GenericLayerWeights<B>],
    local_l: usize,
) -> Result<PostMixerNormPlan<'a, B>> {
    let global_l = stage.start_layer + local_l;
    let lspec = &spec.layers[global_l];
    let lw = &layers[local_l];
    let has_ffn = lspec.ffn.is_some();
    let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(spec.final_norm);

    if has_ffn
        && let (Some(post_attn), Some(post_attn_w), Some(pre_ffn_w)) = (
            lspec.post_mixer_norm,
            lw.post_attn_norm.as_ref(),
            lw.pre_ffn_norm.as_ref(),
        )
        && is_plus_one_norm(post_attn.kind)
        && is_plus_one_norm(pre_ffn_spec.kind)
    {
        return Ok(PostMixerNormPlan::FusedPlusOne {
            post_eps: post_attn.eps,
            post_w: post_attn_w,
            pre_ffn_eps: pre_ffn_spec.eps,
            pre_ffn_w,
        });
    }

    let post = lspec.post_mixer_norm.zip(lw.post_attn_norm.as_ref());
    let pre_ffn = if has_ffn {
        let w = lw
            .pre_ffn_norm
            .as_ref()
            .or(lw.post_attn_norm.as_ref())
            .context("FFN layer requires pre_ffn_norm or post_attn_norm")?;
        Some((pre_ffn_spec, w))
    } else {
        None
    };
    Ok(PostMixerNormPlan::Separate { post, pre_ffn })
}

/// Execution plan for post-FFN norm + residual add + optional fused next-layer pre-mixer norm.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA, ROCm, and Metal backends")
)]
pub(super) enum PostFfnNormPlan<'a, B> {
    /// Fused `post_norm_add_rmsnorm` kernel (`post_ffn` is `(1 + w)` and optional next layer is
    /// stage-local and also `(1 + w)`).
    FusedPlusOne {
        post_eps: f32,
        post_w: &'a B,
        next_eps: f32,
        next_w: &'a B,
        fuse_next: bool,
    },
    /// Separate post-FFN norm (if any) + residual add (no next-layer fusion).
    Separate { post: Option<(NormSpec, &'a B)> },
}

/// Resolves the post-FFN norm + residual + next-layer pre-mixer norm fusion plan for `local_l`.
/// Never fuses across pipeline stage boundaries (`local_l + 1 < layers.len()`).
#[must_use]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", target_os = "macos")),
    expect(dead_code, reason = "used by CUDA, ROCm, and Metal backends")
)]
pub(super) fn plan_post_ffn_norm<'a, B>(
    spec: &DecoderArchSpec,
    stage: StageRange,
    layers: &'a [GenericLayerWeights<B>],
    local_l: usize,
) -> PostFfnNormPlan<'a, B> {
    let global_l = stage.start_layer + local_l;
    let lspec = &spec.layers[global_l];
    let lw = &layers[local_l];

    if let (Some(post_ffn), Some(post_ffn_w)) = (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
        && is_plus_one_norm(post_ffn.kind)
    {
        let next_info = if local_l + 1 < layers.len() {
            layers[local_l + 1].input_norm.as_ref().and_then(|nw| {
                let np = spec.layers[global_l + 1]
                    .pre_mixer_norm
                    .unwrap_or(spec.final_norm);
                is_plus_one_norm(np.kind).then_some((nw, np.eps))
            })
        } else {
            None
        };
        let (fuse_next, next_w, next_eps) = match next_info {
            Some((nw, eps)) => (true, nw, eps),
            None => (false, post_ffn_w, post_ffn.eps),
        };
        return PostFfnNormPlan::FusedPlusOne {
            post_eps: post_ffn.eps,
            post_w: post_ffn_w,
            next_eps,
            next_w,
            fuse_next,
        };
    }

    PostFfnNormPlan::Separate {
        post: lspec.post_ffn_norm.zip(lw.post_ffn_norm.as_ref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_loader::HostAllocator;

    #[test]
    fn kv_slot_slices_unpacks_single_and_batched() {
        let single = KvSlotSlices::from_addressing(
            DecoderKvAddressing::SingleSlot {
                slot: 2,
                pos0: 15,
                global_base: 128,
                global_limit: 512,
            },
            7,
        );
        assert_eq!(single.rows_per_slice, 7);
        assert_eq!(single.as_slice().len(), 1);
        assert_eq!(
            single.as_slice()[0],
            KvSlotSlice {
                slot: 2,
                pos0: 15,
                global_base: 128,
                global_limit: 512,
                row_idx: 0,
            }
        );

        let batched = KvSlotSlices::from_addressing(
            DecoderKvAddressing::BatchedSlots {
                slots: &[1, 3],
                positions: &[10, 20],
                global_bases: &[0, 64],
                global_limits: &[64, 64],
            },
            2,
        );
        assert_eq!(batched.rows_per_slice, 1);
        assert_eq!(batched.as_slice().len(), 2);
        assert_eq!(batched.as_slice()[1].slot, 3);
        assert_eq!(batched.as_slice()[1].row_idx, 1);
    }

    #[test]
    fn per_slot_kv_allocation_and_snapshot_roundtrip() -> Result<()> {
        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "max_position_embeddings": 256,
                "layer_norm_epsilon": 1e-5,
                "tie_word_embeddings": false,
                "hybrid_override_pattern": "*M",
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "sliding_window": 8,
                "mamba_num_heads": 2,
                "mamba_head_dim": 8,
                "ssm_state_size": 4,
                "n_groups": 1,
                "conv_kernel": 4,
                "chunk_size": 16,
                "time_step_min": 0.001,
                "time_step_max": 0.1,
                "time_step_floor": 1e-4,
                "time_step_limit": [0.0, 1.0],
                "mlp_hidden_act": "relu2",
                "intermediate_size": 128
            }"#,
        )?;
        let mut spec = spec;
        if let MixerSpec::GqaAttn { window, .. } = &mut spec.layers[0].mixer {
            *window = Some(8);
        }
        let stage = StageRange::full(spec.layers.len());
        let sizing = KvSizing {
            capacity: 32,
            swa_ring_cap: 8 + SWA_RING_EXTRA,
            swa_slot_bytes: (8 + SWA_RING_EXTRA) * 32 * 2,
        };
        let mut caches = allocate_per_slot_layer_kv(
            &spec,
            &HostAllocator,
            sizing,
            32,
            2,
            DecoderKvMode::Bf16,
            false,
            stage,
            "test",
        )?;
        assert_eq!(
            per_slot_swa_snapshot_layout(&caches, sizing.swa_slot_bytes),
            (1, sizing.swa_slot_bytes)
        );
        let mamba_layout = per_slot_mamba_snapshot_layout(&caches);
        assert_eq!(mamba_layout.len(), 1);

        if let PerSlotLayerKv::SwaBf16(slots) = &mut caches[0] {
            slots[1].0.fill(0xAB);
            slots[1].1.fill(0xCD);
        }
        let mut snap = SwaPrefixSnapshot {
            tokens: vec![1, 2],
            swa_k: vec![vec![0u8; sizing.swa_slot_bytes]],
            swa_v: vec![vec![0u8; sizing.swa_slot_bytes]],
            mamba_conv: vec![vec![0u8; mamba_layout[0].0]],
            mamba_ssm: vec![vec![0u8; mamba_layout[0].1]],
            dflash_k: Vec::new(),
            dflash_v: Vec::new(),
            remote_snap_id: 0,
        };
        copy_per_slot_kv_snapshot_to_host(
            &caches,
            sizing.swa_slot_bytes,
            1,
            &mut snap,
            |buf, n, dst| {
                dst.copy_from_slice(&buf[..n]);
                Ok::<(), anyhow::Error>(())
            },
        )?;
        assert!(snap.swa_k[0].iter().all(|&b| b == 0xAB));
        assert!(snap.swa_v[0].iter().all(|&b| b == 0xCD));

        restore_per_slot_kv_snapshot_from_host(
            &mut caches,
            sizing.swa_slot_bytes,
            0,
            &snap,
            |src, buf| {
                buf.copy_from_slice(src);
                Ok::<(), anyhow::Error>(())
            },
        )?;
        if let PerSlotLayerKv::SwaBf16(slots) = &caches[0] {
            assert!(slots[0].0.iter().all(|&b| b == 0xAB));
            assert!(slots[0].1.iter().all(|&b| b == 0xCD));
        }

        // Verify plus-one norm helper sanity.
        assert!(is_plus_one_norm(NormSpec::one_plus_w(1e-6).kind));
        Ok(())
    }

    const ONE: DecoderKvAddressing<'_> = DecoderKvAddressing::SingleSlot {
        slot: 0,
        pos0: 3,
        global_base: 0,
        global_limit: 64,
    };
    const TWO: DecoderKvAddressing<'_> = DecoderKvAddressing::BatchedSlots {
        slots: &[0, 1],
        positions: &[3, 5],
        global_bases: &[0, 64],
        global_limits: &[64, 64],
    };

    fn rope(partial_rotary_factor: f64) -> PosEncSpec {
        PosEncSpec::Rope {
            theta: 1e6,
            partial_rotary_factor,
        }
    }

    #[test]
    fn gqa_path_per_attention_shape() {
        const HOST: GqaPath = GqaPath::Host { gpu_attn: false };
        const HOST_QK: GqaPath = GqaPath::Host { gpu_attn: true };
        const GPU: GqaPath = GqaPath::GpuSingle;
        // The CUDA capabilities that select a path.
        let caps = DriverCaps {
            gpu_attn_exact_128: true,
            max_gpu_attn_head_dim: 128,
            gpu_weighted_qk_norm: true,
            ..DriverCaps::default()
        };
        let weightless = QkNormSpec::Weightless {
            eps: 1e-6,
            scale_factor: 1.0,
        };
        let weighted = |norm_kind| QkNormSpec::RmsNorm {
            norm_kind,
            eps: 1e-6,
        };
        let l2 = QkNormSpec::L2Clip { threshold: 1.0 };
        let mrope = PosEncSpec::MRope {
            theta: 1e6,
            partial_rotary_factor: 1.0,
            section: [24, 20, 20],
            interleaved: true,
        };
        // (name, head_dim, n_q / n_kv, window, qk_norm, pos_enc, path)
        #[rustfmt::skip]
        let cases = [
            ("qwen3", 128, 4, 0, weighted(NormKind::Standard), rope(1.0), GPU),
            ("gemma3-27b", 128, 2, 0, weighted(NormKind::OnePlusW), rope(1.0), GPU),
            ("gemma3-27b swa", 128, 2, 64, weighted(NormKind::OnePlusW), rope(1.0), GPU),
            ("muse swa", 128, 16, 64, weightless, rope(1.0), GPU),
            ("muse global", 128, 16, 0, weightless, PosEncSpec::None, GPU),
            ("weighted NoPE", 128, 4, 0, weighted(NormKind::Standard), PosEncSpec::None, HOST_QK),
            ("weighted partial RoPE", 128, 4, 0, weighted(NormKind::Standard), rope(0.5), HOST_QK),
            ("weightless partial RoPE", 128, 4, 0, weightless, rope(0.5), HOST_QK),
            ("weighted M-RoPE", 128, 4, 0, weighted(NormKind::Standard), mrope, HOST_QK),
            ("llama", 128, 3, 0, QkNormSpec::None, rope(1.0), GPU),
            ("mistral swa", 128, 4, 64, QkNormSpec::None, rope(1.0), GPU),
            ("no norm, partial RoPE", 128, 4, 0, QkNormSpec::None, rope(0.5), HOST_QK),
            ("nemotron global", 128, 16, 0, QkNormSpec::None, PosEncSpec::None, HOST_QK),
            ("l2 clip", 128, 4, 0, l2, rope(1.0), HOST_QK),
            ("wide sharing", 128, 32, 0, weighted(NormKind::Standard), rope(1.0), HOST),
            ("smollm2", 64, 3, 0, QkNormSpec::None, rope(1.0), HOST),
            ("gemma3-1b", 256, 4, 0, weighted(NormKind::OnePlusW), rope(1.0), HOST),
        ];
        for (name, head_dim, sharing, window, qk_norm, pos_enc, want) in cases {
            for output_gate in [false, true] {
                let g = AttnGeom {
                    n_q: 2 * sharing,
                    n_kv: 2,
                    head_dim,
                    window,
                    use_rope: 1,
                    rope_theta: 1e6,
                    qk_norm,
                    output_gate,
                    scale: 1.0,
                };
                // The driver has no batched kernels, so batched slots run one at a time.
                let has = |id| matches!(id, KernelId::DflashQkNormRopeKv | KernelId::RopeKvBf16);
                let plan = |mode| plan_gqa_path(&caps, has, g, &pos_enc, mode, false);
                assert_eq!(plan(ONE), want, "{name}");
                let batched = if want == GPU {
                    GqaPath::GpuBatched
                } else {
                    want
                };
                assert_eq!(plan(TWO), batched, "{name} batched");
                // Without these two kernels, only weightless layers stay on the GPU.
                let bare = plan_gqa_path(&caps, |_| false, g, &pos_enc, ONE, false);
                let on_gpu = want == GPU && qk_norm == weightless;
                assert_eq!(bare == GPU, on_gpu, "{name} without the kernels");
            }
        }
    }

    #[test]
    fn host_fallback_copies_only_used_rows() {
        let rows = |s: &[Range<usize>; 2]| s.iter().map(Range::len).sum::<usize>();
        for kv_cap in [256, 131_072] {
            let r = host_kv_rows(100..101, 0, true, kv_cap, false);
            assert_eq!((r.read, r.write), ([0..100, 0..0], [100..101, 0..0]));
            let r = host_kv_rows(100..228, 0, false, kv_cap, false);
            assert_eq!(rows(&r.read), 0, "GPU attention needs no read-back");
            assert_eq!(rows(&r.write), 128);
        }
        // Ring of 40 rows, window 8: rows 93..100 are visible and wrap to 13..20.
        let r = host_kv_rows(100..102, 8, true, 40, true);
        assert_eq!((r.read, r.write), ([13..20, 0..0], [20..22, 0..0]));
        let r = host_kv_rows(119..123, 8, true, 40, true);
        assert_eq!((r.read, r.write), ([32..39, 0..0], [39..40, 0..3]));
        let r = host_kv_rows(3..4, 8, true, 40, true);
        assert_eq!((r.read, r.write), ([0..3, 0..0], [3..4, 0..0]));
    }

    #[test]
    fn vulkan_alignment_checks_all_batched_bases_and_wide_mqa_rejects_nvfp4() {
        let vk_caps = DriverCaps {
            gpu_attn_exact_128: false,
            max_gpu_attn_head_dim: 128,
            min_storage_offset_align: 256,
            ..DriverCaps::default()
        };
        let g = AttnGeom {
            n_q: 4,
            n_kv: 1,
            head_dim: 64,
            window: 0,
            use_rope: 1,
            rope_theta: 1e6,
            qk_norm: QkNormSpec::RmsNorm {
                norm_kind: NormKind::Standard,
                eps: 1e-6,
            },
            output_gate: false,
            scale: 1.0,
        };
        // row_bytes = 128; base 0 is 256-aligned, base 65 is misaligned by 128 bytes.
        let mis = DecoderKvAddressing::BatchedSlots {
            slots: &[0, 1],
            positions: &[2, 4],
            global_bases: &[0, 65],
            global_limits: &[64, 64],
        };
        assert_eq!(
            plan_gqa_path(&vk_caps, |_| false, g, &rope(1.0), mis, false),
            GqaPath::Host { gpu_attn: false }
        );
        // Wide-sharing MQA (32:1) must not allocate NVFP4 KV because GPU attention rejects >16.
        let mqa = siphon::MixerSpec::GqaAttn {
            n_q: 32,
            n_kv: 1,
            head_dim: 128,
            window: None,
            pos_enc: PosEncSpec::None,
            qk_norm: QkNormSpec::Weightless {
                eps: 1e-6,
                scale_factor: 1.0,
            },
            output_gate: false,
            kv_enc: siphon::KvCacheEncSpec::Bf16,
        };
        assert!(!super::super::common::is_layer_nvfp4_kv(
            &mqa,
            siphon::DecoderKvMode::Nvfp4
        ));
    }

    #[test]
    fn vulkan_and_rocm_generalize_gpu_qk_across_head_dims_and_one_plus_w() {
        const HOST: GqaPath = GqaPath::Host { gpu_attn: false };
        const HOST_QK: GqaPath = GqaPath::Host { gpu_attn: true };
        const GPU: GqaPath = GqaPath::GpuSingle;
        let caps = DriverCaps {
            gpu_attn_exact_128: false,
            max_gpu_attn_head_dim: 512,
            gpu_weighted_qk_norm: true,
            ..DriverCaps::default()
        };
        let weighted = |norm_kind| QkNormSpec::RmsNorm {
            norm_kind,
            eps: 1e-6,
        };
        let has = |id| matches!(id, KernelId::DflashQkNormRopeKv | KernelId::RopeKvBf16);
        let cases = [
            ("smollm2-64", 64, 3, 0, QkNormSpec::None, rope(1.0), GPU),
            ("llama-128", 128, 4, 0, QkNormSpec::None, rope(1.0), GPU),
            ("mistral-swa", 128, 4, 64, QkNormSpec::None, rope(1.0), GPU),
            (
                "qwen3-128",
                128,
                4,
                0,
                weighted(NormKind::Standard),
                rope(1.0),
                GPU,
            ),
            (
                "gemma3-256",
                256,
                2,
                0,
                weighted(NormKind::OnePlusW),
                rope(1.0),
                GPU,
            ),
            (
                "gemma3-256-swa",
                256,
                2,
                64,
                weighted(NormKind::OnePlusW),
                rope(1.0),
                GPU,
            ),
            (
                "partial-rope",
                128,
                4,
                0,
                QkNormSpec::None,
                rope(0.5),
                HOST_QK,
            ),
            (
                "odd-head-dim",
                65,
                2,
                0,
                QkNormSpec::None,
                rope(1.0),
                HOST_QK,
            ),
            (
                "oversized-hd",
                1024,
                2,
                0,
                QkNormSpec::None,
                rope(1.0),
                HOST,
            ),
        ];
        for (name, head_dim, sharing, window, qk_norm, pos_enc, want) in cases {
            let g = AttnGeom {
                n_q: 2 * sharing,
                n_kv: 2,
                head_dim,
                window,
                use_rope: 1,
                rope_theta: 1e6,
                qk_norm,
                output_gate: false,
                scale: 1.0,
            };
            assert_eq!(
                plan_gqa_path(&caps, has, g, &pos_enc, ONE, false),
                want,
                "{name}"
            );
        }
    }

    #[test]
    fn scaled_rope_and_batched_gpu_qk_plan() {
        let caps = DriverCaps {
            gpu_attn_exact_128: false,
            max_gpu_attn_head_dim: 512,
            gpu_weighted_qk_norm: true,
            ..DriverCaps::default()
        };
        let has = |id| matches!(id, KernelId::DflashQkNormRopeKv | KernelId::RopeKvBf16);
        let scaled = PosEncSpec::ScaledRope {
            theta: 500_000.0,
            partial_rotary_factor: 1.0,
            scaling: siphon::RopeScalingSpec::Llama3 {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            },
        };
        let llama_g = AttnGeom {
            n_q: 24,
            n_kv: 8,
            head_dim: 64,
            window: 0,
            use_rope: 1,
            rope_theta: 500_000.0,
            qk_norm: QkNormSpec::None,
            output_gate: false,
            scale: 1.0,
        };
        assert_eq!(
            plan_gqa_path(&caps, has, llama_g, &scaled, ONE, false),
            GqaPath::Host { gpu_attn: true },
            "ScaledRope must route QK RoPE to host while keeping GPU attention"
        );

        let has_batched = |id| {
            matches!(
                id,
                KernelId::QkNormRopeKvBf16Batched
                    | KernelId::WeightedQkNormRopeKvBf16Batched
                    | KernelId::RopeKvBf16Batched
            )
        };
        assert!(can_use_gpu_qk_batched(
            &caps,
            &has_batched,
            llama_g,
            &rope(1.0)
        ));
        assert!(!can_use_gpu_qk_batched(
            &caps,
            &has_batched,
            llama_g,
            &scaled
        ));
        let gemma_g = AttnGeom {
            head_dim: 256,
            qk_norm: QkNormSpec::RmsNorm {
                norm_kind: NormKind::OnePlusW,
                eps: 1e-6,
            },
            ..llama_g
        };
        assert!(can_use_gpu_qk_batched(
            &caps,
            &has_batched,
            gemma_g,
            &rope(1.0)
        ));
    }
}
