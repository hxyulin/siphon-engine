//! Same-node multi-GPU zero-pageable pinned-host async DMA and CUDA event stage transport.
//!
//! Double-buffers `CU_MEMHOSTALLOC_PORTABLE` page-locked host memory paired with
//! `CU_EVENT_DISABLE_TIMING` cross-stream CUDA events (or direct `cuMemcpyPeerAsync` when P2P is
//! enabled) so same-node CUDA stages never block on `stream.synchronize()` or allocate pageable
//! CPU `Vec<u8>` bounce buffers.

use anyhow::{Result, ensure};

use crate::decoder_engine::transport::ActivationWireFormat;

#[cfg(any(target_os = "linux", target_os = "windows"))]
use {
    crate::gpu::Gpu,
    anyhow::Context as _,
    cudarc::driver::{CudaContext, sys},
    std::{ffi::c_void, ptr, sync::Arc},
};

/// Default ring depth per inter-stage DMA link (double-buffered for full overlap).
pub const DEFAULT_STAGE_DMA_SLOTS: usize = 2;
/// Byte alignment applied to every pinned staging slot (256 B CUDA DMA alignment).
pub const STAGE_DMA_ALIGN_BYTES: usize = 256;

/// Active transport mode selected for a same-node CUDA stage link.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageLinkMode {
    PeerToPeerAsync,
    PinnedHostAsync,
    Unavailable,
}

/// Rounds `bytes` up to the next multiple of power-of-two `align`.
pub fn align_up(bytes: usize, align: usize) -> Result<usize> {
    ensure!(align > 0 && align.is_power_of_two(), "bad align {align}");
    let mask = align - 1;
    let bumped = bytes
        .checked_add(mask)
        .ok_or_else(|| anyhow::anyhow!("align_up overflow"))?;
    Ok(bumped & !mask)
}

/// Computes wire payload bytes for `n_toks` rows of `hidden` elements in `wire_fmt`.
pub fn activation_payload_bytes(
    n_toks: usize,
    hidden: usize,
    wire_fmt: ActivationWireFormat,
) -> Result<usize> {
    let elems = n_toks
        .checked_mul(hidden)
        .ok_or_else(|| anyhow::anyhow!("activation element count overflow"))?;
    match wire_fmt {
        ActivationWireFormat::Bf16 => elems
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("BF16 byte size overflow")),
        ActivationWireFormat::Fp8E4m3 => n_toks
            .checked_mul(4)
            .and_then(|s| s.checked_add(elems))
            .ok_or_else(|| anyhow::anyhow!("FP8 byte size overflow")),
    }
}

/// Validated byte geometry for a multi-slot inter-stage DMA ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageDmaGeometry {
    pub max_tokens: usize,
    pub hidden: usize,
    pub wire_fmt: ActivationWireFormat,
    pub num_slots: usize,
    pub slot_bytes: usize,
}

impl StageDmaGeometry {
    pub fn for_activations(
        max_tokens: usize,
        hidden: usize,
        wire_fmt: ActivationWireFormat,
        num_slots: usize,
    ) -> Result<Self> {
        ensure!(
            max_tokens > 0 && hidden > 0 && num_slots > 0,
            "DMA dims must be > 0"
        );
        let raw = activation_payload_bytes(max_tokens, hidden, wire_fmt)?;
        let slot_bytes = align_up(raw.max(1), STAGE_DMA_ALIGN_BYTES)?;
        Ok(Self {
            max_tokens,
            hidden,
            wire_fmt,
            num_slots,
            slot_bytes,
        })
    }

    pub fn validate_transfer(&self, bytes: usize, slot_idx: usize) -> Result<()> {
        ensure!(slot_idx < self.num_slots, "DMA slot {slot_idx} OOB");
        ensure!(bytes <= self.slot_bytes, "DMA transfer {bytes} B OOB");
        Ok(())
    }

    #[must_use]
    pub const fn total_pinned_bytes(&self) -> usize {
        self.slot_bytes.saturating_mul(self.num_slots)
    }
}

/// Slot reservation ticket produced by [`StageDmaRing::acquire_next`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageDmaTicket {
    pub slot_idx: usize,
    pub seq: u64,
    pub bytes: usize,
    pub needs_reuse_wait: bool,
}

/// Platform-independent double-buffered ring slot scheduler and telemetry tracker.
#[derive(Debug, Clone)]
pub struct StageDmaRing {
    geometry: StageDmaGeometry,
    next_slot: usize,
    next_seq: u64,
    slot_recorded_seq: Vec<u64>,
    total_transfers: u64,
    total_bytes: u64,
}

impl StageDmaRing {
    #[must_use]
    pub fn new(geometry: StageDmaGeometry) -> Self {
        Self {
            geometry,
            next_slot: 0,
            next_seq: 1,
            slot_recorded_seq: vec![0; geometry.num_slots],
            total_transfers: 0,
            total_bytes: 0,
        }
    }

    #[must_use]
    pub const fn geometry(&self) -> StageDmaGeometry {
        self.geometry
    }
    #[must_use]
    pub const fn total_transfers(&self) -> u64 {
        self.total_transfers
    }
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[must_use]
    pub fn slot_needs_wait(&self, slot_idx: usize) -> bool {
        self.slot_recorded_seq
            .get(slot_idx)
            .is_some_and(|&s| s != 0)
    }

    pub fn acquire_next(&mut self, bytes: usize) -> Result<StageDmaTicket> {
        let slot_idx = self.next_slot;
        self.geometry.validate_transfer(bytes, slot_idx)?;
        let seq = self.next_seq;
        let needs_reuse_wait = self.slot_recorded_seq[slot_idx] != 0;
        self.next_slot = (slot_idx + 1) % self.geometry.num_slots;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        Ok(StageDmaTicket {
            slot_idx,
            seq,
            bytes,
            needs_reuse_wait,
        })
    }

    pub fn mark_h2d_recorded(&mut self, slot_idx: usize, seq: u64, bytes: usize) -> Result<()> {
        self.geometry.validate_transfer(bytes, slot_idx)?;
        self.slot_recorded_seq[slot_idx] = seq;
        self.total_transfers = self.total_transfers.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes as u64);
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
struct PinnedDmaSlot {
    host_ptr: *mut c_void,
    ev_d2h: sys::CUevent,
    ev_h2d: sys::CUevent,
    h2d_recorded: bool,
}

/// Zero-pageable double-buffered CUDA stage link (`CU_MEMHOSTALLOC_PORTABLE` +
/// `CU_EVENT_DISABLE_TIMING` cross-stream events, or direct `cuMemcpyPeerAsync` when P2P is on).
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub struct CudaPinnedStageLink {
    pub src_ordinal: usize,
    pub dst_ordinal: usize,
    src_ctx: Arc<CudaContext>,
    dst_ctx: Arc<CudaContext>,
    ring: StageDmaRing,
    slots: Vec<PinnedDmaSlot>,
    p2p_enabled: bool,
}

// SAFETY: CUDA contexts, portable host pointers, and event handles are process-global driver
// handles; every method binds the target context and takes `&mut self` for exclusive access.
#[cfg(any(target_os = "linux", target_os = "windows"))]
unsafe impl Send for CudaPinnedStageLink {}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl CudaPinnedStageLink {
    pub fn new(
        src_ctx: Arc<CudaContext>,
        dst_ctx: Arc<CudaContext>,
        src_ordinal: usize,
        dst_ordinal: usize,
        geometry: StageDmaGeometry,
        p2p_enabled: bool,
    ) -> Result<Self> {
        let mut link = Self {
            src_ordinal,
            dst_ordinal,
            src_ctx,
            dst_ctx,
            ring: StageDmaRing::new(geometry),
            slots: Vec::with_capacity(geometry.num_slots),
            p2p_enabled,
        };
        let ev_flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as std::ffi::c_uint;
        for idx in 0..geometry.num_slots {
            let (mut hp, mut d2h, mut h2d) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            link.src_ctx.bind_to_thread()?;
            // SAFETY: `src_ctx` is bound; allocates `slot_bytes` portable pinned bytes.
            unsafe {
                sys::cuMemHostAlloc(
                    &raw mut hp,
                    geometry.slot_bytes,
                    sys::CU_MEMHOSTALLOC_PORTABLE,
                )
            }
            .result()
            .with_context(|| format!("cuMemHostAlloc slot {idx}"))?;
            // Push immediately so `Drop` frees partially initialized resources on error.
            link.slots.push(PinnedDmaSlot {
                host_ptr: hp,
                ev_d2h: d2h,
                ev_h2d: h2d,
                h2d_recorded: false,
            });
            let slot = link.slots.last_mut().expect("pushed slot");
            // SAFETY: `src_ctx` is bound; creates `ev_d2h` in `src_ctx`.
            unsafe { sys::cuEventCreate(&raw mut d2h, ev_flags) }
                .result()
                .context("cuEventCreate(d2h)")?;
            slot.ev_d2h = d2h;
            link.dst_ctx.bind_to_thread()?;
            // SAFETY: `dst_ctx` is bound; creates `ev_h2d` in `dst_ctx`.
            unsafe { sys::cuEventCreate(&raw mut h2d, ev_flags) }
                .result()
                .context("cuEventCreate(h2d)")?;
            slot.ev_h2d = h2d;
        }
        Ok(link)
    }

    pub fn try_new_auto_p2p(src: &Gpu, dst: &Gpu, geometry: StageDmaGeometry) -> Result<Self> {
        let p2p = src.enable_peer_access(dst).unwrap_or(false);
        Self::new(
            Arc::clone(src.context()),
            Arc::clone(dst.context()),
            src.ordinal(),
            dst.ordinal(),
            geometry,
            p2p,
        )
    }

    /// Async D2D transfer via double-buffered pinned host memory or P2P with **zero
    /// `stream.synchronize()`** and **zero pageable CPU allocations**.
    ///
    /// # Safety
    ///
    /// Streams and device pointers must be valid on their respective contexts for `bytes` bytes.
    pub unsafe fn transfer_d2d_via_pinned_async(
        &mut self,
        src_stream: sys::CUstream,
        src_dptr: sys::CUdeviceptr,
        dst_stream: sys::CUstream,
        dst_dptr: sys::CUdeviceptr,
        bytes: usize,
        slot_idx: usize,
    ) -> Result<()> {
        self.ring.geometry().validate_transfer(bytes, slot_idx)?;
        if bytes == 0 {
            return Ok(());
        }
        let slot = &mut self.slots[slot_idx];
        self.src_ctx.bind_to_thread()?;
        if slot.h2d_recorded {
            // SAFETY: `src_stream` waits on prior `ev_h2d` before reusing `slot`.
            unsafe { sys::cuStreamWaitEvent(src_stream, slot.ev_h2d, 0) }
                .result()
                .context("cuStreamWaitEvent(ev_h2d)")?;
        }
        if self.p2p_enabled {
            // SAFETY: caller guarantees valid pointers/streams and P2P is enabled.
            unsafe {
                sys::cuMemcpyPeerAsync(
                    dst_dptr,
                    self.dst_ctx.cu_ctx(),
                    src_dptr,
                    self.src_ctx.cu_ctx(),
                    bytes,
                    src_stream,
                )
            }
            .result()
            .context("cuMemcpyPeerAsync")?;
        } else {
            // SAFETY: `slot.host_ptr` is portable pinned memory of `slot_bytes >= bytes`.
            unsafe { sys::cuMemcpyDtoHAsync_v2(slot.host_ptr, src_dptr, bytes, src_stream) }
                .result()
                .context("cuMemcpyDtoHAsync_v2")?;
        }
        // SAFETY: `ev_d2h` and `src_stream` belong to `src_ctx`.
        unsafe { sys::cuEventRecord(slot.ev_d2h, src_stream) }
            .result()
            .context("cuEventRecord(ev_d2h)")?;
        self.dst_ctx.bind_to_thread()?;
        // SAFETY: `dst_stream` waits on cross-context event `ev_d2h`.
        unsafe { sys::cuStreamWaitEvent(dst_stream, slot.ev_d2h, 0) }
            .result()
            .context("cuStreamWaitEvent(ev_d2h)")?;
        if !self.p2p_enabled {
            // SAFETY: `ev_d2h` orders `slot.host_ptr[..bytes]` before H2D reads it.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(dst_dptr, slot.host_ptr.cast_const(), bytes, dst_stream)
            }
            .result()
            .context("cuMemcpyHtoDAsync_v2")?;
        }
        // SAFETY: `ev_h2d` and `dst_stream` belong to `dst_ctx`.
        unsafe { sys::cuEventRecord(slot.ev_h2d, dst_stream) }
            .result()
            .context("cuEventRecord(ev_h2d)")?;
        slot.h2d_recorded = true;
        Ok(())
    }

    /// Acquires the next round-robin slot and submits [`Self::transfer_d2d_via_pinned_async`].
    ///
    /// # Safety
    ///
    /// Same preconditions as [`Self::transfer_d2d_via_pinned_async`].
    pub unsafe fn transfer_next_d2d_async(
        &mut self,
        src_stream: sys::CUstream,
        src_dptr: sys::CUdeviceptr,
        dst_stream: sys::CUstream,
        dst_dptr: sys::CUdeviceptr,
        bytes: usize,
    ) -> Result<usize> {
        let t = self.ring.acquire_next(bytes)?;
        // SAFETY: forwarded under identical caller invariants.
        unsafe {
            self.transfer_d2d_via_pinned_async(
                src_stream, src_dptr, dst_stream, dst_dptr, bytes, t.slot_idx,
            )?;
        }
        self.ring.mark_h2d_recorded(t.slot_idx, t.seq, bytes)?;
        Ok(t.slot_idx)
    }

    #[must_use]
    pub const fn mode(&self) -> StageLinkMode {
        if self.p2p_enabled {
            StageLinkMode::PeerToPeerAsync
        } else {
            StageLinkMode::PinnedHostAsync
        }
    }
    #[must_use]
    pub const fn ring(&self) -> &StageDmaRing {
        &self.ring
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl Drop for CudaPinnedStageLink {
    fn drop(&mut self) {
        for s in self.slots.drain(..) {
            let _ = self.dst_ctx.bind_to_thread();
            if !s.ev_h2d.is_null() {
                let _ = unsafe { sys::cuEventDestroy_v2(s.ev_h2d) };
            }
            let _ = self.src_ctx.bind_to_thread();
            if !s.ev_d2h.is_null() {
                let _ = unsafe { sys::cuEventDestroy_v2(s.ev_d2h) };
            }
            if !s.host_ptr.is_null() {
                let _ = unsafe { sys::cuMemFreeHost(s.host_ptr) };
            }
        }
    }
}

/// Integration handle so `cuda.rs` / `registry.rs` can opt into zero-pageable DMA transfers.
pub struct LocalCudaStageLink {
    pub src_ordinal: usize,
    pub dst_ordinal: usize,
    pub geometry: StageDmaGeometry,
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    inner: CudaPinnedStageLink,
}

impl LocalCudaStageLink {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub fn connect(
        src: &Gpu,
        dst: &Gpu,
        max_toks: usize,
        hidden: usize,
        fmt: ActivationWireFormat,
    ) -> Result<Self> {
        let geometry =
            StageDmaGeometry::for_activations(max_toks, hidden, fmt, DEFAULT_STAGE_DMA_SLOTS)?;
        let inner = CudaPinnedStageLink::try_new_auto_p2p(src, dst, geometry)?;
        Ok(Self {
            src_ordinal: src.ordinal(),
            dst_ordinal: dst.ordinal(),
            geometry,
            inner,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    pub fn unsupported(
        src_ordinal: usize,
        dst_ordinal: usize,
        max_toks: usize,
        hidden: usize,
        fmt: ActivationWireFormat,
    ) -> Result<Self> {
        let geometry =
            StageDmaGeometry::for_activations(max_toks, hidden, fmt, DEFAULT_STAGE_DMA_SLOTS)?;
        Ok(Self {
            src_ordinal,
            dst_ordinal,
            geometry,
        })
    }

    #[must_use]
    pub const fn mode(&self) -> StageLinkMode {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            self.inner.mode()
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            StageLinkMode::Unavailable
        }
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub const fn cuda_link_mut(&mut self) -> &mut CudaPinnedStageLink {
        &mut self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_and_geometry_bounds_checks() {
        for (input, exp) in [(0, 0), (1, 256), (256, 256), (257, 512)] {
            assert_eq!(align_up(input, 256).unwrap(), exp);
        }
        assert!(align_up(16, 0).is_err() && align_up(16, 24).is_err());
        assert!(align_up(usize::MAX, 256).is_err());

        let bf16 =
            StageDmaGeometry::for_activations(256, 4096, ActivationWireFormat::Bf16, 2).unwrap();
        assert_eq!(
            (bf16.slot_bytes, bf16.total_pinned_bytes()),
            (2 << 20, 4 << 20)
        );
        bf16.validate_transfer(0, 0).unwrap();
        bf16.validate_transfer(bf16.slot_bytes, 1).unwrap();
        assert!(bf16.validate_transfer(bf16.slot_bytes + 1, 0).is_err());
        assert!(bf16.validate_transfer(128, 2).is_err());

        let fp8 =
            StageDmaGeometry::for_activations(13, 3072, ActivationWireFormat::Fp8E4m3, 2).unwrap();
        assert_eq!(
            (fp8.slot_bytes % STAGE_DMA_ALIGN_BYTES, fp8.slot_bytes),
            (0, 40_192)
        );
        for (t, h, s) in [(0, 64, 2), (8, 0, 2), (8, 64, 0)] {
            assert!(
                StageDmaGeometry::for_activations(t, h, ActivationWireFormat::Bf16, s).is_err()
            );
        }
    }

    #[test]
    fn double_buffered_ring_schedules_slots_and_tracks_reuse_waits() {
        let geom =
            StageDmaGeometry::for_activations(64, 128, ActivationWireFormat::Bf16, 2).unwrap();
        let mut ring = StageDmaRing::new(geom);
        assert!(!ring.slot_needs_wait(0) && !ring.slot_needs_wait(1));
        for (slot, bytes) in [(0, 4096), (1, 8192)] {
            let t = ring.acquire_next(bytes).unwrap();
            assert_eq!((t.slot_idx, t.needs_reuse_wait), (slot, false));
            ring.mark_h2d_recorded(t.slot_idx, t.seq, t.bytes).unwrap();
        }
        for step in 0..4u64 {
            let bytes = 1024 * ((step as usize) + 1);
            let t = ring.acquire_next(bytes).unwrap();
            assert_eq!(
                (t.slot_idx, t.seq, t.needs_reuse_wait),
                ((step as usize) % 2, step + 3, true)
            );
            ring.mark_h2d_recorded(t.slot_idx, t.seq, t.bytes).unwrap();
        }
        assert!(ring.slot_needs_wait(0) && ring.slot_needs_wait(1));
        assert_eq!((ring.total_transfers(), ring.total_bytes()), (6, 22_528));
        assert!(ring.acquire_next(geom.slot_bytes + 1).is_err());
        assert_eq!(ring.acquire_next(512).unwrap().slot_idx, 0);
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn non_cuda_local_stage_link_stub_reports_unavailable_and_geometry() {
        let link =
            LocalCudaStageLink::unsupported(0, 1, 128, 256, ActivationWireFormat::Bf16).unwrap();
        assert_eq!(
            (link.mode(), link.src_ordinal, link.dst_ordinal),
            (StageLinkMode::Unavailable, 0, 1)
        );
        assert_eq!(
            (link.geometry.num_slots, link.geometry.slot_bytes),
            (2, 128 * 256 * 2)
        );
    }
}
