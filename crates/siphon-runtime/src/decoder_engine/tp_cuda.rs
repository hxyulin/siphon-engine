//! Same-node NVIDIA CUDA tensor-parallel collective communication ([`TpCudaComm`]).
//!
//! Provides an in-place `BF16` AllReduce (`sum` in `FP32`, stored back as `BF16` in identical
//! rank order `0..world_size` across every rank so shards stay bit-exact) and a fused small-batch
//! `AllReduce + ResidualAdd + RMSNorm` fast path across three runtime modes:
//!
//! 1. **P2P Direct GPU Collective** (`p2p_enabled = true`):
//!    Uses per-rank double-buffered symmetric VRAM staging buffers, per-block system-scope
//!    `release`/`acquire` barrier signals, and per-block device monotonic step counters so the
//!    entire AllReduce (or fused AllReduce + ResidualAdd + RMSNorm) runs in a single GPU kernel
//!    launch with zero host synchronization and full CUDA Graph capture/replay compatibility.
//! 2. **Zero-Copy Mapped-Host GPU Collective** (`p2p_enabled = false`, default on PCIe no-P2P
//!    multi-GPU hosts such as 2x RTX 4090):
//!    Allocates portable UVA-mapped pinned host staging and signal arrays
//!    (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`) sharing the exact same GPU
//!    collective kernels and CUDA Graph compatibility for decode (`M <= 16` / `<= 256K` elems),
//!    and switches to async PCIe Copy Engine DMA-pipelined transfers (`cuMemcpyDtoHAsync_v2` +
//!    `cuEventRecord` + `cuStreamWaitEvent` + `cuMemcpyHtoDAsync_v2` + local-VRAM slice
//!    reduction) for large-M prefill (`> 256K` elems) outside CUDA Graph capture.
//! 3. **Host-Pinned CPU Fallback** (`SIPHON_TP_HOST_FALLBACK=1` or if `DEVICEMAP` allocation fails):
//!    Uses page-locked cacheable host staging slots ([`PinnedBuf<u16>`]) + [`std::sync::Barrier`].

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::{
    collections::{BTreeSet, HashMap},
    ffi::c_void,
    fmt,
    path::Path,
    sync::{
        Arc, Barrier, RwLock,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    thread::{self, JoinHandle},
};

use anyhow::{Context as _, Result, anyhow, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _,
        DevicePtrMut as _, LaunchConfig, sys,
    },
    nvrtc::{CompileError, CompileOptions, compile_ptx_with_opts},
};
use half::bf16;
use siphon::{DecoderArchSpec, DecoderKvMode, arch_spec::TpShard};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        GenericDecoderEngine, StageInput, StageRange,
        common::{load_and_validate_dense_gqa_spec, resolve_stage},
        cuda::{CudaDecoderBackend, MAX_GENERIC_CUDA_BATCH},
        driver::{
            TP_DMA_PIPELINE_MIN_ELEMS, TP_FUSED_NORM_MAX_TOKS, TpCollectiveRegime, TpCommKind,
            can_use_fused_tp_res_rmsnorm, select_tp_allreduce_regime,
        },
        transport::OwnedKvAddressing,
    },
    gpu::{Gpu, KernelArgs, PinnedBuf},
    kv_pool::SwaPrefixSnapshot,
    nvfp4_host::bf16_bits_to_f32,
};

/// Maximum tensor-parallel world size supported by [`TpCudaComm`].
pub(crate) const MAX_TP_WORLD_SIZE: usize = 8;

/// Fixed CTA grid size for the GPU one-shot AllReduce and fused AllReduce+ResidualAdd+RMSNorm
/// kernels.
///
/// Keeping `gridDim.x` constant across every call (decode and prefill alike) ensures every block
/// advances its per-block monotonic step counter in lockstep and stays well below the SM count of
/// every Ampere/Ada/Blackwell GPU so no cross-GPU scheduling deadlock can occur.
const P2P_GRID_BLOCKS: u32 = TP_FUSED_NORM_MAX_TOKS as u32;

/// Threads per CTA for the GPU collective kernels.
const P2P_BLOCK_THREADS: u32 = 256;

struct CollectiveRankFns {
    allreduce_1shot: CudaFunction,
    allreduce_res_rmsnorm: CudaFunction,
    reduce_slices: CudaFunction,
}

fn compile_collective_kernels(
    ctx: &Arc<CudaContext>,
) -> Result<(Arc<CudaModule>, CollectiveRankFns)> {
    let (major, minor) = ctx
        .compute_capability()
        .context("reading CUDA compute capability for TP collective kernels")?;
    let arch_name = format!("sm_{major}{minor}");
    let arch_opt = format!("--gpu-architecture=compute_{major}{minor}");
    let opts = CompileOptions {
        options: vec![arch_opt],
        name: Some("laminar_tp_collectives.cu".to_owned()),
        ..CompileOptions::default()
    };
    let source = siphon_kernels::emit_collective_cuda_source(siphon_kernels::cuda_arch_to_laminar(
        &arch_name,
    ))
    .with_context(|| format!("emitting Laminar collective CUDA source for {arch_name}"))?;
    let ptx = compile_ptx_with_opts(&source, opts).map_err(|err| match err {
        CompileError::CompileError {
            nvrtc,
            options,
            log,
        } => anyhow::anyhow!(
            "NVRTC failed compiling laminar_tp_collectives.cu ({nvrtc:?}, opts={options:?}):\n{}",
            log.to_string_lossy()
        ),
        other => anyhow::anyhow!("NVRTC failed compiling laminar_tp_collectives.cu: {other}"),
    })?;
    let module = ctx
        .load_module(ptx)
        .context("loading laminar_tp_collectives CUDA module")?;
    let allreduce_1shot = module
        .load_function("laminar_tp_allreduce_1shot_bf16")
        .context("loading laminar_tp_allreduce_1shot_bf16 CUDA kernel")?;
    let allreduce_res_rmsnorm = module
        .load_function("laminar_tp_allreduce_res_rmsnorm_bf16")
        .context("loading laminar_tp_allreduce_res_rmsnorm_bf16 CUDA kernel")?;
    let reduce_slices = module
        .load_function("laminar_tp_reduce_slices_bf16")
        .context("loading laminar_tp_reduce_slices_bf16 CUDA kernel")?;
    Ok((
        module,
        CollectiveRankFns {
            allreduce_1shot,
            allreduce_res_rmsnorm,
            reduce_slices,
        },
    ))
}

fn is_stream_capturing(stream: &CudaStream) -> bool {
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: `stream.cu_stream()` is a valid CUDA stream handle and `status` is a valid out-pointer.
    unsafe { sys::cuStreamIsCapturing(stream.cu_stream(), &raw mut status) }
        .result()
        .is_ok()
        && status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
}

/// Page-locked portable host allocation mapped into every GPU context via UVA
/// (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP`).
struct PortableMappedHostBuf {
    host_ptr: *mut c_void,
    dev_ptr: u64,
    ctx: Arc<CudaContext>,
}

// SAFETY: `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` host memory is valid across all
// CUDA contexts and OS threads until freed in `Drop` (after all streams synchronize).
unsafe impl Send for PortableMappedHostBuf {}
// SAFETY: Shared read/write coordination is enforced by GPU-side release/acquire barriers or
// double-buffered CUDA events in `GpuDirectComm` / `DmaPipelineState`.
unsafe impl Sync for PortableMappedHostBuf {}

impl PortableMappedHostBuf {
    fn alloc_zeros(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        ctx.bind_to_thread()
            .context("binding CUDA context for portable mapped-host allocation")?;
        let alloc_bytes = bytes.max(16);
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        // SAFETY: `host_ptr` is a valid out-pointer and `alloc_bytes >= 16`.
        unsafe { sys::cuMemHostAlloc(&raw mut host_ptr, alloc_bytes, flags) }
            .result()
            .context("cuMemHostAlloc(PORTABLE | DEVICEMAP)")?;
        // SAFETY: `host_ptr` owns `alloc_bytes` writable bytes in page-locked host RAM.
        unsafe {
            std::ptr::write_bytes(host_ptr.cast::<u8>(), 0, alloc_bytes);
        }
        let mut dev_ptr: sys::CUdeviceptr = 0;
        // SAFETY: `host_ptr` was allocated with `CU_MEMHOSTALLOC_DEVICEMAP` on this context.
        let map_res =
            unsafe { sys::cuMemHostGetDevicePointer_v2(&raw mut dev_ptr, host_ptr, 0) }.result();
        if let Err(err) = map_res {
            // SAFETY: free the just-allocated host memory before returning the error.
            let _ = unsafe { sys::cuMemFreeHost(host_ptr) };
            return Err(err)
                .context("cuMemHostGetDevicePointer_v2 for portable mapped-host buffer");
        }
        Ok(Self {
            host_ptr,
            dev_ptr,
            ctx: Arc::clone(ctx),
        })
    }

    fn verify_uva_on_context(&self, ctx: &Arc<CudaContext>) -> Result<()> {
        ctx.bind_to_thread()
            .context("binding peer CUDA context to verify portable UVA mapping")?;
        let mut peer_dev_ptr: sys::CUdeviceptr = 0;
        // SAFETY: `self.host_ptr` was allocated with `CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP`.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&raw mut peer_dev_ptr, self.host_ptr, 0) }
            .result()
            .context("cuMemHostGetDevicePointer_v2 on peer CUDA context")?;
        ensure!(
            peer_dev_ptr == self.dev_ptr,
            "portable mapped-host UVA pointer mismatch across contexts ({peer_dev_ptr:#x} != {:#x})",
            self.dev_ptr
        );
        Ok(())
    }
}

impl Drop for PortableMappedHostBuf {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        // SAFETY: `host_ptr` was allocated by `cuMemHostAlloc`, and `GpuDirectComm::drop`
        // synchronizes every rank stream before any `PortableMappedHostBuf` field is dropped.
        unsafe {
            let _ = sys::cuMemFreeHost(self.host_ptr);
        }
    }
}

/// Async PCIe Copy Engine DMA-pipelined AllReduce state for large-M prefill on `MappedHost`
/// (`n_elems > TP_DMA_PIPELINE_MIN_ELEMS` outside CUDA Graph capture).
///
/// Uses dedicated 2-slot double-buffered pinned host buffers, per-rank D2H and H2D-done CUDA
/// events, and local VRAM peer staging slices so the GPU streams overlap with zero
/// `stream.synchronize()`.
struct DmaPipelineState {
    slot_stride_bytes: usize,
    host_slots: Vec<PortableMappedHostBuf>,
    ev_d2h: Vec<[CudaEvent; 2]>,
    ev_h2d_done: Vec<[CudaEvent; 2]>,
    peer_vram: Vec<Vec<CudaSlice<u8>>>,
    rank_dma_step: Vec<AtomicUsize>,
    barrier: Barrier,
}

impl DmaPipelineState {
    fn new(streams: &[Arc<CudaStream>], slot_stride_elems: usize) -> Result<Self> {
        let world_size = streams.len();
        let slot_stride_bytes = slot_stride_elems
            .checked_mul(2)
            .context("DMA pipeline slot byte size overflow")?;
        let double_bytes = slot_stride_bytes
            .checked_mul(2)
            .context("DMA pipeline double-buffer byte size overflow")?;

        let mut host_slots = Vec::with_capacity(world_size);
        let mut ev_d2h = Vec::with_capacity(world_size);
        let mut ev_h2d_done = Vec::with_capacity(world_size);
        let mut peer_vram = Vec::with_capacity(world_size);
        let mut rank_dma_step = Vec::with_capacity(world_size);

        for (rank, stream) in streams.iter().enumerate() {
            let ctx = stream.context();
            ctx.bind_to_thread()
                .with_context(|| format!("binding CUDA context for DMA pipeline rank {rank}"))?;
            host_slots.push(
                PortableMappedHostBuf::alloc_zeros(ctx, double_bytes)
                    .with_context(|| format!("allocating DMA host staging for TP rank {rank}"))?,
            );
            let ev_flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
            ev_d2h.push([
                ctx.new_event(ev_flags)
                    .with_context(|| format!("creating DMA D2H event[0] for TP rank {rank}"))?,
                ctx.new_event(ev_flags)
                    .with_context(|| format!("creating DMA D2H event[1] for TP rank {rank}"))?,
            ]);
            ev_h2d_done.push([
                ctx.new_event(ev_flags)
                    .with_context(|| format!("creating DMA H2D event[0] for TP rank {rank}"))?,
                ctx.new_event(ev_flags)
                    .with_context(|| format!("creating DMA H2D event[1] for TP rank {rank}"))?,
            ]);
            let mut local_peers = Vec::with_capacity(world_size.saturating_sub(1));
            for p_idx in 0..world_size.saturating_sub(1) {
                local_peers.push(stream.alloc_zeros::<u8>(slot_stride_bytes).with_context(
                    || format!("allocating DMA VRAM peer slice {p_idx} on TP rank {rank}"),
                )?);
            }
            peer_vram.push(local_peers);
            rank_dma_step.push(AtomicUsize::new(0));
        }

        Ok(Self {
            slot_stride_bytes,
            host_slots,
            ev_d2h,
            ev_h2d_done,
            peer_vram,
            rank_dma_step,
            barrier: Barrier::new(world_size),
        })
    }

    fn all_reduce_bf16_in_place(
        &self,
        rank: usize,
        world_size: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
        reduce_fn: &CudaFunction,
    ) -> Result<()> {
        let step = self.rank_dma_step[rank].fetch_add(1, Ordering::Relaxed);
        let slot = step & 1;
        let slot_byte_off = slot * self.slot_stride_bytes;
        let bytes = n_elems * 2;

        stream
            .context()
            .bind_to_thread()
            .with_context(|| format!("binding CUDA context for DMA AllReduce on rank {rank}"))?;

        // Step 1: Ensure every peer has finished reading `host_slots[rank][slot]` from `step - 2`
        // before overwriting it via async D2H.
        if step >= 2 {
            for (p, peer_events) in self.ev_h2d_done.iter().enumerate().take(world_size) {
                if p == rank {
                    continue;
                }
                stream.wait(&peer_events[slot]).with_context(|| {
                    format!("DMA AllReduce rank {rank} waiting on peer {p} H2D-done event")
                })?;
            }
        }

        // Step 2: Enqueue async D2H into this rank's pinned host slot and record `ev_d2h`.
        {
            // SAFETY: `slot_byte_off + bytes <= double_bytes` within `host_slots[rank]`.
            let dst_host = unsafe {
                self.host_slots[rank]
                    .host_ptr
                    .cast::<u8>()
                    .add(slot_byte_off)
                    .cast::<c_void>()
            };
            let (src_dptr, _guard) = dev_buf.device_ptr(stream);
            // SAFETY: `dst_host` points to `bytes` of page-locked host RAM and `src_dptr` holds
            // at least `bytes` on `stream`.
            unsafe { sys::cuMemcpyDtoHAsync_v2(dst_host, src_dptr, bytes, stream.cu_stream()) }
                .result()
                .with_context(|| format!("DMA AllReduce D2H copy on TP rank {rank}"))?;
            self.ev_d2h[rank][slot]
                .record(stream)
                .with_context(|| format!("recording DMA D2H event on TP rank {rank}"))?;
        }

        // CPU-only enqueue barrier (~1-2 us, zero stream.synchronize()): guarantees every peer
        // has submitted `ev_d2h[p][slot].record(...)` before any rank calls `stream.wait(...)`.
        self.barrier.wait();

        // Step 3: Wait GPU-side for each peer's D2H event, async H2D into local VRAM scratch,
        // and record `ev_h2d_done[rank][slot]`.
        stream.context().bind_to_thread()?;
        for p in 0..world_size {
            if p == rank {
                continue;
            }
            let peer_idx = if p < rank { p } else { p - 1 };
            stream.wait(&self.ev_d2h[p][slot]).with_context(|| {
                format!("DMA AllReduce rank {rank} waiting on peer {p} D2H event")
            })?;
            // SAFETY: `slot_byte_off + bytes <= double_bytes` within `host_slots[p]`.
            let src_host = unsafe {
                self.host_slots[p]
                    .host_ptr
                    .cast::<u8>()
                    .add(slot_byte_off)
                    .cast::<c_void>()
            };
            let (dst_dptr, _guard) = self.peer_vram[rank][peer_idx].device_ptr(stream);
            // SAFETY: `src_host` holds `bytes` initialized by peer `p`'s D2H (ordered by
            // `ev_d2h[p][slot]`), and `dst_dptr` holds `slot_stride_bytes >= bytes` on `stream`.
            unsafe { sys::cuMemcpyHtoDAsync_v2(dst_dptr, src_host, bytes, stream.cu_stream()) }
                .result()
                .with_context(|| {
                    format!("DMA AllReduce H2D copy from peer {p} on TP rank {rank}")
                })?;
        }
        self.ev_h2d_done[rank][slot]
            .record(stream)
            .with_context(|| format!("recording DMA H2D-done event on TP rank {rank}"))?;

        // CPU-only enqueue barrier: guarantees every peer has submitted `stream.wait(ev_d2h)` and
        // `ev_h2d_done.record(...)` before any rank can enter `step + 2` and reuse `slot`.
        self.barrier.wait();

        // Step 4: Reduce all rank slices in fixed order `0..world_size` on local VRAM in-place.
        self.launch_reduce_slices(rank, world_size, stream, dev_buf, n_elems, reduce_fn)
    }

    fn launch_reduce_slices(
        &self,
        rank: usize,
        world_size: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
        reduce_fn: &CudaFunction,
    ) -> Result<()> {
        let out_ptr = dev_buf.device_ptr_mut(stream).0;
        let mut in_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        for (p, dst_in) in in_ptrs.iter_mut().enumerate().take(world_size) {
            *dst_in = if p == rank {
                out_ptr
            } else {
                let peer_idx = if p < rank { p } else { p - 1 };
                self.peer_vram[rank][peer_idx].device_ptr(stream).0
            };
        }
        let mut args = KernelArgs::default();
        for &ptr in &in_ptrs {
            args.arg(ptr);
        }
        args.arg(out_ptr).arg(world_size as u32).arg(n_elems as u32);

        let grid_x = n_elems
            .div_ceil(8)
            .div_ceil(P2P_BLOCK_THREADS as usize)
            .clamp(1, 256) as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (P2P_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `args` matches `laminar_tp_reduce_slices_bf16`'s 11 parameters in exact order;
        // every active `in_ptrs[p]` and `out_ptr` holds at least `n_elems * 2` bytes on `stream`.
        unsafe { args.launch(stream, reduce_fn, cfg) }
            .with_context(|| format!("launching DMA slice reduction on TP rank {rank}"))
    }
}

fn verify_portable_uva_mesh(
    streams: &[Arc<CudaStream>],
    stage_bufs: &[PortableMappedHostBuf],
    signal_bufs: &[PortableMappedHostBuf],
) -> Result<()> {
    for (owner, (stage, sig)) in stage_bufs.iter().zip(signal_bufs).enumerate() {
        for (peer, peer_stream) in streams.iter().enumerate() {
            if peer == owner {
                continue;
            }
            stage.verify_uva_on_context(peer_stream.context())?;
            sig.verify_uva_on_context(peer_stream.context())?;
        }
    }
    Ok(())
}

enum GpuDirectBacking {
    P2p {
        _stage_bufs: Vec<CudaSlice<u8>>,
        _signal_bufs: Vec<CudaSlice<u32>>,
    },
    MappedHost {
        _stage_bufs: Vec<PortableMappedHostBuf>,
        _signal_bufs: Vec<PortableMappedHostBuf>,
    },
}

struct GpuDirectComm {
    kind: TpCommKind,
    slot_stride_elems: usize,
    p2p_ptrs: [u64; MAX_TP_WORLD_SIZE],
    signal_ptrs: [u64; MAX_TP_WORLD_SIZE],
    step_ptrs: [u64; MAX_TP_WORLD_SIZE],
    rank_fns: Vec<CollectiveRankFns>,
    dma_pipeline: Option<DmaPipelineState>,
    _rank_modules: Vec<Arc<CudaModule>>,
    _backing: GpuDirectBacking,
    _step_bufs: Vec<CudaSlice<u32>>,
    streams: Vec<Arc<CudaStream>>,
}

impl GpuDirectComm {
    fn new_p2p(streams: &[Arc<CudaStream>], max_elems: usize) -> Result<Self> {
        let world_size = streams.len();
        let slot_stride_elems = max_elems.next_multiple_of(8);
        let stage_bytes = slot_stride_elems
            .checked_mul(4) // 2 double-buffer slots * 2 bytes per BF16 element
            .context("P2P staging buffer size overflow")?;
        let n_blocks = P2P_GRID_BLOCKS as usize;

        let mut p2p_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut signal_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut step_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut rank_fns = Vec::with_capacity(world_size);
        let mut rank_modules = Vec::with_capacity(world_size);
        let mut stage_bufs = Vec::with_capacity(world_size);
        let mut signal_bufs = Vec::with_capacity(world_size);
        let mut step_bufs = Vec::with_capacity(world_size);

        for (rank, stream) in streams.iter().enumerate() {
            stream
                .context()
                .bind_to_thread()
                .with_context(|| format!("binding CUDA context for TP rank {rank}"))?;

            let stage_buf = stream
                .alloc_zeros::<u8>(stage_bytes)
                .with_context(|| format!("allocating P2P staging buffer for TP rank {rank}"))?;
            p2p_ptrs[rank] = stage_buf.device_ptr(stream).0;

            let signal_buf = stream
                .alloc_zeros::<u32>(n_blocks)
                .with_context(|| format!("allocating P2P signal buffer for TP rank {rank}"))?;
            signal_ptrs[rank] = signal_buf.device_ptr(stream).0;

            let step_buf = stream
                .alloc_zeros::<u32>(n_blocks)
                .with_context(|| format!("allocating P2P step counter for TP rank {rank}"))?;
            step_ptrs[rank] = step_buf.device_ptr(stream).0;

            let (module, fns) = compile_collective_kernels(stream.context())
                .with_context(|| format!("compiling TP collective kernels for TP rank {rank}"))?;

            // Guarantee zero-initialized signals and counters are globally visible before any
            // cross-GPU collective launches.
            stream
                .synchronize()
                .with_context(|| format!("synchronizing TP rank {rank} after P2P init"))?;

            stage_bufs.push(stage_buf);
            signal_bufs.push(signal_buf);
            step_bufs.push(step_buf);
            rank_modules.push(module);
            rank_fns.push(fns);
        }

        Ok(Self {
            kind: TpCommKind::P2p,
            slot_stride_elems,
            p2p_ptrs,
            signal_ptrs,
            step_ptrs,
            rank_fns,
            dma_pipeline: None,
            _rank_modules: rank_modules,
            _backing: GpuDirectBacking::P2p {
                _stage_bufs: stage_bufs,
                _signal_bufs: signal_bufs,
            },
            _step_bufs: step_bufs,
            streams: streams.to_vec(),
        })
    }

    fn new_mapped_host(streams: &[Arc<CudaStream>], max_elems: usize) -> Result<Self> {
        let world_size = streams.len();
        let slot_stride_elems = max_elems.next_multiple_of(8);
        let stage_bytes = slot_stride_elems
            .checked_mul(4) // 2 double-buffer slots * 2 bytes per BF16 element
            .context("MappedHost staging buffer size overflow")?;
        let n_blocks = P2P_GRID_BLOCKS as usize;
        let signal_bytes = n_blocks
            .checked_mul(4)
            .context("MappedHost signal buffer size overflow")?;

        let mut p2p_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut signal_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut step_ptrs = [0u64; MAX_TP_WORLD_SIZE];
        let mut rank_fns = Vec::with_capacity(world_size);
        let mut rank_modules = Vec::with_capacity(world_size);
        let mut stage_bufs = Vec::with_capacity(world_size);
        let mut signal_bufs = Vec::with_capacity(world_size);
        let mut step_bufs = Vec::with_capacity(world_size);

        for (rank, stream) in streams.iter().enumerate() {
            let ctx = stream.context();
            ctx.bind_to_thread()
                .with_context(|| format!("binding CUDA context for MappedHost TP rank {rank}"))?;

            let stage_buf =
                PortableMappedHostBuf::alloc_zeros(ctx, stage_bytes).with_context(|| {
                    format!("allocating MappedHost staging buffer for TP rank {rank}")
                })?;
            p2p_ptrs[rank] = stage_buf.dev_ptr;

            let signal_buf =
                PortableMappedHostBuf::alloc_zeros(ctx, signal_bytes).with_context(|| {
                    format!("allocating MappedHost signal buffer for TP rank {rank}")
                })?;
            signal_ptrs[rank] = signal_buf.dev_ptr;

            let step_buf = stream.alloc_zeros::<u32>(n_blocks).with_context(|| {
                format!("allocating step counter for MappedHost TP rank {rank}")
            })?;
            step_ptrs[rank] = step_buf.device_ptr(stream).0;

            let (module, fns) = compile_collective_kernels(ctx)
                .with_context(|| format!("compiling TP collective kernels for TP rank {rank}"))?;

            stream
                .synchronize()
                .with_context(|| format!("synchronizing TP rank {rank} after MappedHost init"))?;

            stage_bufs.push(stage_buf);
            signal_bufs.push(signal_buf);
            step_bufs.push(step_buf);
            rank_modules.push(module);
            rank_fns.push(fns);
        }

        // Verify every peer CUDA context maps each portable staging & signal allocation at the
        // identical UVA address before advertising `MappedHost` mode.
        verify_portable_uva_mesh(streams, &stage_bufs, &signal_bufs)?;

        let dma_pipeline = DmaPipelineState::new(streams, slot_stride_elems)?;
        for (rank, stream) in streams.iter().enumerate() {
            stream.context().bind_to_thread()?;
            stream
                .synchronize()
                .with_context(|| format!("synchronizing TP rank {rank} after DMA pipeline init"))?;
        }

        Ok(Self {
            kind: TpCommKind::MappedHost,
            slot_stride_elems,
            p2p_ptrs,
            signal_ptrs,
            step_ptrs,
            rank_fns,
            dma_pipeline: Some(dma_pipeline),
            _rank_modules: rank_modules,
            _backing: GpuDirectBacking::MappedHost {
                _stage_bufs: stage_bufs,
                _signal_bufs: signal_bufs,
            },
            _step_bufs: step_bufs,
            streams: streams.to_vec(),
        })
    }

    fn all_reduce_bf16_in_place(
        &self,
        rank: usize,
        world_size: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
    ) -> Result<()> {
        let in_graph = self.kind == TpCommKind::MappedHost
            && n_elems > TP_DMA_PIPELINE_MIN_ELEMS
            && is_stream_capturing(stream);
        match select_tp_allreduce_regime(self.kind, n_elems, in_graph) {
            TpCollectiveRegime::NoOp => Ok(()),
            TpCollectiveRegime::GpuOneShot => {
                self.launch_allreduce_1shot(rank, world_size, stream, dev_buf, n_elems)
            }
            TpCollectiveRegime::DmaPipelined => {
                if let Some(dma) = &self.dma_pipeline {
                    dma.all_reduce_bf16_in_place(
                        rank,
                        world_size,
                        stream,
                        dev_buf,
                        n_elems,
                        &self.rank_fns[rank].reduce_slices,
                    )
                } else {
                    self.launch_allreduce_1shot(rank, world_size, stream, dev_buf, n_elems)
                }
            }
            TpCollectiveRegime::HostPinnedCpu => {
                unreachable!("GpuDirectComm never dispatches HostPinnedCpu")
            }
        }
    }

    fn launch_allreduce_1shot(
        &self,
        rank: usize,
        world_size: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
    ) -> Result<()> {
        let out_ptr = dev_buf.device_ptr_mut(stream).0;
        let mut args = KernelArgs::default();
        for &ptr in &self.p2p_ptrs {
            args.arg(ptr);
        }
        for &sig in &self.signal_ptrs {
            args.arg(sig);
        }
        args.arg(out_ptr)
            .arg(self.step_ptrs[rank])
            .arg(rank as u32)
            .arg(world_size as u32)
            .arg(self.slot_stride_elems as u32)
            .arg(n_elems as u32);

        let cfg = LaunchConfig {
            grid_dim: (P2P_GRID_BLOCKS, 1, 1),
            block_dim: (P2P_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `args` matches `laminar_tp_allreduce_1shot_bf16`'s 22 parameters in exact order
        // and type; all peer staging/signal buffers live for the lifetime of `self`, and
        // `out_ptr` holds at least `n_elems * 2` bytes on `stream`.
        unsafe { args.launch(stream, &self.rank_fns[rank].allreduce_1shot, cfg) }.with_context(
            || {
                format!(
                    "launching {} 1-shot AllReduce on TP rank {rank}",
                    self.kind.label()
                )
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "matches laminar_tp_allreduce_res_rmsnorm_bf16 28-argument ABI"
    )]
    fn launch_allreduce_res_rmsnorm(
        &self,
        rank: usize,
        world_size: usize,
        stream: &Arc<CudaStream>,
        partial: &CudaSlice<u8>,
        residual: &mut CudaSlice<u8>,
        norm_w: &CudaSlice<u8>,
        normed_out: &mut CudaSlice<u8>,
        n_toks: usize,
        hidden: usize,
        eps: f32,
        plus_one: bool,
    ) -> Result<()> {
        let mut args = KernelArgs::default();
        for &ptr in &self.p2p_ptrs {
            args.arg(ptr);
        }
        for &sig in &self.signal_ptrs {
            args.arg(sig);
        }
        args.arg(partial.device_ptr(stream).0)
            .arg(residual.device_ptr_mut(stream).0)
            .arg(norm_w.device_ptr(stream).0)
            .arg(normed_out.device_ptr_mut(stream).0)
            .arg(self.step_ptrs[rank])
            .arg(rank as u32)
            .arg(world_size as u32)
            .arg(self.slot_stride_elems as u32)
            .arg(n_toks as u32)
            .arg(hidden as u32)
            .arg(eps)
            .arg(u32::from(plus_one));

        let cfg = LaunchConfig {
            grid_dim: (P2P_GRID_BLOCKS, 1, 1),
            block_dim: (P2P_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `args` matches `laminar_tp_allreduce_res_rmsnorm_bf16`'s 28 parameters in exact
        // order and type; every device buffer and peer staging/signal allocation is validated.
        unsafe { args.launch(stream, &self.rank_fns[rank].allreduce_res_rmsnorm, cfg) }
            .with_context(|| {
                format!(
                    "launching {} fused AllReduce+ResidualAdd+RMSNorm on TP rank {rank}",
                    self.kind.label()
                )
            })
    }
}

impl Drop for GpuDirectComm {
    fn drop(&mut self) {
        // Synchronize every rank stream before Rust drops `_backing` (`cuMemFreeHost` / VRAM),
        // `dma_pipeline` (`CudaEvent` / host slots), and `_step_bufs`.
        for stream in &self.streams {
            let _ = stream.context().bind_to_thread();
            let _ = stream.synchronize();
        }
    }
}

struct HostPinnedComm {
    in_slots: Vec<RwLock<PinnedBuf<u16>>>,
    out_slots: Vec<RwLock<PinnedBuf<u16>>>,
    barrier: Barrier,
    streams: Vec<Arc<CudaStream>>,
}

impl HostPinnedComm {
    fn new(streams: &[Arc<CudaStream>], max_elems: usize) -> Result<Self> {
        let world_size = streams.len();
        let mut in_slots = Vec::with_capacity(world_size);
        let mut out_slots = Vec::with_capacity(world_size);
        for (rank, stream) in streams.iter().enumerate() {
            stream
                .context()
                .bind_to_thread()
                .with_context(|| format!("binding CUDA context for TP host-pinned rank {rank}"))?;
            in_slots.push(RwLock::new(
                PinnedBuf::<u16>::zeros(stream, max_elems).with_context(|| {
                    format!("allocating pinned D2H staging buffer for TP rank {rank}")
                })?,
            ));
            out_slots.push(RwLock::new(
                PinnedBuf::<u16>::zeros(stream, max_elems).with_context(|| {
                    format!("allocating pinned H2D staging buffer for TP rank {rank}")
                })?,
            ));
        }
        Ok(Self {
            in_slots,
            out_slots,
            barrier: Barrier::new(world_size),
            streams: streams.to_vec(),
        })
    }

    fn all_reduce_bf16_in_place(
        &self,
        rank: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
    ) -> Result<()> {
        let bytes = n_elems * 2;
        stream.context().bind_to_thread()?;

        // Phase 1: D2H copy this rank's partial output into its pinned host slot and wait for DMA.
        {
            let mut slot = self.in_slots[rank]
                .write()
                .map_err(|_| anyhow::anyhow!("TP host-pinned input slot lock poisoned"))?;
            let dst_ptr = slot.as_mut_slice().as_mut_ptr().cast::<c_void>();
            let (src_dptr, _guard) = dev_buf.device_ptr(stream);
            // SAFETY: `slot` holds `max_elems >= n_elems` elements of `u16` in page-locked host
            // memory, and `dev_buf` holds at least `n_elems * 2` bytes on `stream`'s context.
            unsafe { sys::cuMemcpyDtoHAsync_v2(dst_ptr, src_dptr, bytes, stream.cu_stream()) }
                .result()
                .with_context(|| format!("TP host-pinned D2H copy on rank {rank}"))?;
            stream
                .synchronize()
                .with_context(|| format!("TP host-pinned D2H sync on rank {rank}"))?;
        }

        // Wait for every rank to finish D2H before reading peer slots.
        self.barrier.wait();

        // Phase 2: Sum all ranks in fixed rank order 0..world_size in FP32 -> BF16 into this
        // rank's output pinned slot.
        {
            let mut readers = Vec::with_capacity(self.in_slots.len());
            for slot_lock in &self.in_slots {
                readers.push(
                    slot_lock
                        .read()
                        .map_err(|_| anyhow::anyhow!("TP host-pinned input slot lock poisoned"))?,
                );
            }
            let mut out_slot = self.out_slots[rank]
                .write()
                .map_err(|_| anyhow::anyhow!("TP host-pinned output slot lock poisoned"))?;
            let out = &mut out_slot.as_mut_slice()[..n_elems];
            for (i, dst) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for reader in &readers {
                    acc += bf16_bits_to_f32(reader.as_slice()[i]);
                }
                *dst = bf16::from_f32(acc).to_bits();
            }
        }

        // Wait for every rank to finish reading `in_slots` before any rank can enter the next
        // AllReduce and overwrite its `in_slots[rank]`.
        self.barrier.wait();

        // Phase 3: Async H2D copy back into `dev_buf` on `stream`.
        // `out_slots[rank]` will not be rewritten until the next AllReduce's Phase 1 completes
        // `stream.synchronize()`, which guarantees this async H2D DMA has already finished.
        {
            let out_slot = self.out_slots[rank]
                .read()
                .map_err(|_| anyhow::anyhow!("TP host-pinned output slot lock poisoned"))?;
            let src_ptr = out_slot.as_slice().as_ptr().cast::<c_void>();
            stream.context().bind_to_thread()?;
            let (dst_dptr, _guard) = dev_buf.device_ptr_mut(stream);
            // SAFETY: `out_slot` holds `max_elems >= n_elems` initialized `u16` elements in
            // page-locked memory, and `dev_buf` holds at least `bytes` bytes on `stream`.
            unsafe { sys::cuMemcpyHtoDAsync_v2(dst_dptr, src_ptr, bytes, stream.cu_stream()) }
                .result()
                .with_context(|| format!("TP host-pinned H2D copy on rank {rank}"))?;
        }

        Ok(())
    }
}

impl Drop for HostPinnedComm {
    fn drop(&mut self) {
        for stream in &self.streams {
            let _ = stream.context().bind_to_thread();
            let _ = stream.synchronize();
        }
    }
}

enum TpCommMode {
    SingleRank,
    GpuDirect(Box<GpuDirectComm>),
    HostPinned(HostPinnedComm),
}

/// Shared same-node CUDA tensor-parallel communicator (`Arc<TpCudaComm>` across all TP ranks).
pub(crate) struct TpCudaComm {
    world_size: usize,
    max_elems: usize,
    mode: TpCommMode,
}

impl fmt::Debug for TpCudaComm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TpCudaComm")
            .field("world_size", &self.world_size)
            .field("max_elems", &self.max_elems)
            .field("mode", &self.comm_kind())
            .finish_non_exhaustive()
    }
}

impl TpCudaComm {
    /// Initializes a same-node CUDA TP communicator across `streams` (`1..=8` ranks) sized for
    /// AllReduces of up to `max_elems` `BF16` elements (`max_chunk * hidden`).
    ///
    /// - When `p2p_enabled` is `true` and `streams.len() > 1`, allocates symmetric double-buffered
    ///   VRAM staging buffers and compiles the GPU collective kernels on each rank's context.
    /// - When `p2p_enabled` is `false` and `SIPHON_TP_HOST_FALLBACK != "1"`, allocates portable
    ///   zero-copy mapped-host staging & signal arrays (`CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP`)
    ///   plus DMA-pipelined prefill resources.
    /// - Falls back to `HostPinnedComm` if `SIPHON_TP_HOST_FALLBACK=1` or if `DEVICEMAP`
    ///   allocation fails.
    pub(crate) fn new(
        streams: &[Arc<CudaStream>],
        max_elems: usize,
        p2p_enabled: bool,
    ) -> Result<Self> {
        let world_size = streams.len();
        ensure!(
            (1..=MAX_TP_WORLD_SIZE).contains(&world_size),
            "TpCudaComm world_size ({world_size}) must be in 1..={MAX_TP_WORLD_SIZE}"
        );
        ensure!(max_elems > 0, "TpCudaComm max_elems must be positive");

        let mode = if world_size == 1 {
            TpCommMode::SingleRank
        } else if p2p_enabled {
            TpCommMode::GpuDirect(Box::new(GpuDirectComm::new_p2p(streams, max_elems)?))
        } else if std::env::var("SIPHON_TP_HOST_FALLBACK").ok().as_deref() == Some("1") {
            TpCommMode::HostPinned(HostPinnedComm::new(streams, max_elems)?)
        } else {
            match GpuDirectComm::new_mapped_host(streams, max_elems) {
                Ok(mapped) => TpCommMode::GpuDirect(Box::new(mapped)),
                Err(e) => {
                    eprintln!(
                        "[tp-cuda] MappedHost (DEVICEMAP) init failed ({e:#}); falling back to HostPinned AllReduce"
                    );
                    TpCommMode::HostPinned(HostPinnedComm::new(streams, max_elems)?)
                }
            }
        };

        Ok(Self {
            world_size,
            max_elems,
            mode,
        })
    }

    /// Returns the active communicator transport mode.
    #[must_use]
    pub(crate) const fn comm_kind(&self) -> TpCommKind {
        match &self.mode {
            TpCommMode::SingleRank => TpCommKind::SingleRank,
            TpCommMode::GpuDirect(comm) => comm.kind,
            TpCommMode::HostPinned(_) => TpCommKind::HostPinned,
        }
    }

    /// Returns `true` when using the GPU-direct P2P AllReduce path (as opposed to `MappedHost`,
    /// `HostPinned` fallback, or single-rank no-op).
    #[must_use]
    pub(crate) const fn is_p2p(&self) -> bool {
        matches!(self.comm_kind(), TpCommKind::P2p)
    }

    /// Returns `true` when collectives can execute cleanly inside CUDA Graph capture and replay
    /// (`P2p`, `MappedHost`, and `SingleRank`; `false` only for legacy `HostPinned` fallback).
    #[must_use]
    pub(crate) const fn is_gpu_graph_safe(&self) -> bool {
        self.comm_kind().is_gpu_graph_safe()
    }

    /// Number of participating tensor-parallel ranks.
    #[must_use]
    pub(crate) const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Maximum number of `BF16` elements supported in a single AllReduce call.
    #[must_use]
    pub(crate) const fn max_elems(&self) -> usize {
        self.max_elems
    }

    /// Sums the first `n_elems` `BF16` elements of `dev_buf` across all `world_size` ranks in
    /// `FP32` and writes the reduced `BF16` result back into `dev_buf` in-place on `stream`.
    ///
    /// Every rank `0..world_size` must invoke this method collectively with the same `n_elems`.
    pub(crate) fn all_reduce_bf16_in_place(
        &self,
        rank: usize,
        stream: &Arc<CudaStream>,
        dev_buf: &mut CudaSlice<u8>,
        n_elems: usize,
    ) -> Result<()> {
        ensure!(
            rank < self.world_size,
            "TpCudaComm rank {rank} out of bounds for world_size {}",
            self.world_size
        );
        if n_elems == 0 || self.world_size <= 1 {
            return Ok(());
        }
        ensure!(
            n_elems <= self.max_elems,
            "TpCudaComm AllReduce n_elems ({n_elems}) exceeds configured max_elems ({})",
            self.max_elems
        );
        let needed_bytes = n_elems
            .checked_mul(2)
            .context("TpCudaComm byte size overflow")?;
        ensure!(
            dev_buf.len() >= needed_bytes,
            "TpCudaComm dev_buf too small ({} bytes < {needed_bytes} bytes for {n_elems} BF16 elems)",
            dev_buf.len()
        );

        match &self.mode {
            TpCommMode::SingleRank => Ok(()),
            TpCommMode::GpuDirect(comm) => {
                comm.all_reduce_bf16_in_place(rank, self.world_size, stream, dev_buf, n_elems)
            }
            TpCommMode::HostPinned(hp) => {
                hp.all_reduce_bf16_in_place(rank, stream, dev_buf, n_elems)
            }
        }
    }

    /// Optional fused TP AllReduce + in-place ResidualAdd + RMSNorm for small-M decode
    /// (`1..=16` tokens on `P2p` and `MappedHost`).
    ///
    /// Returns `Ok(true)` if executed (updating `residual` and writing `normed_out`), or
    /// `Ok(false)` when ineligible (e.g. `n_toks > 16` prefill or `HostPinned` fallback).
    #[expect(
        clippy::too_many_arguments,
        reason = "matches fused TP AllReduce + ResidualAdd + RMSNorm kernel ABI"
    )]
    pub(crate) fn all_reduce_res_rmsnorm_bf16(
        &self,
        rank: usize,
        stream: &Arc<CudaStream>,
        partial: &CudaSlice<u8>,
        residual: &mut CudaSlice<u8>,
        norm_w: &CudaSlice<u8>,
        normed_out: &mut CudaSlice<u8>,
        n_toks: usize,
        hidden: usize,
        eps: f32,
        plus_one: bool,
    ) -> Result<bool> {
        ensure!(
            rank < self.world_size,
            "TpCudaComm rank {rank} out of bounds for world_size {}",
            self.world_size
        );
        if !can_use_fused_tp_res_rmsnorm(self.comm_kind(), n_toks) || hidden == 0 {
            return Ok(false);
        }
        let n_elems = n_toks
            .checked_mul(hidden)
            .context("TpCudaComm fused res+rmsnorm element count overflow")?;
        if n_elems > self.max_elems {
            return Ok(false);
        }
        let needed_bytes = n_elems
            .checked_mul(2)
            .context("TpCudaComm fused res+rmsnorm byte size overflow")?;
        let norm_w_bytes = hidden
            .checked_mul(2)
            .context("TpCudaComm norm_w byte size overflow")?;
        ensure!(
            partial.len() >= needed_bytes
                && residual.len() >= needed_bytes
                && normed_out.len() >= needed_bytes
                && norm_w.len() >= norm_w_bytes,
            "TpCudaComm fused res+rmsnorm buffer too small (need {needed_bytes} B activations, {norm_w_bytes} B norm_w)"
        );

        match &self.mode {
            TpCommMode::GpuDirect(comm) => {
                comm.launch_allreduce_res_rmsnorm(
                    rank,
                    self.world_size,
                    stream,
                    partial,
                    residual,
                    norm_w,
                    normed_out,
                    n_toks,
                    hidden,
                    eps,
                    plus_one,
                )?;
                Ok(true)
            }
            TpCommMode::SingleRank | TpCommMode::HostPinned(_) => Ok(false),
        }
    }
}

// ============================================================================
// Same-Node Multi-GPU CUDA Tensor-Parallel Decoder Backend
// ============================================================================

#[derive(Clone)]
enum TpStageInput {
    Tokens(Arc<[u32]>),
    HiddenBf16(Arc<[u8]>),
}

impl TpStageInput {
    fn from_borrowed(input: StageInput<'_>) -> Self {
        match input {
            StageInput::Tokens(tokens) => Self::Tokens(Arc::from(tokens)),
            StageInput::HiddenBf16(bytes) => Self::HiddenBf16(Arc::from(bytes)),
        }
    }

    fn as_borrowed(&self) -> StageInput<'_> {
        match self {
            Self::Tokens(tokens) => StageInput::Tokens(tokens),
            Self::HiddenBf16(bytes) => StageInput::HiddenBf16(bytes),
        }
    }
}

struct TpRankInfo {
    device_ordinal: usize,
    device_name: String,
    total_weight_bytes: usize,
    max_batch_limit: usize,
    kv_mode: DecoderKvMode,
    capacity: usize,
    has_snapshots: bool,
}

impl TpRankInfo {
    fn from_backend(backend: &CudaDecoderBackend, device_ordinal: usize) -> Self {
        let (swa_layers, swa_slot_bytes) = backend.swa_snapshot_layout(0);
        let has_snapshots =
            (swa_layers > 0 && swa_slot_bytes > 0) || !backend.mamba_snapshot_layout(0).is_empty();
        Self {
            device_ordinal,
            device_name: backend.device_name(),
            total_weight_bytes: backend.total_weight_bytes(),
            max_batch_limit: backend.max_batch_limit(),
            kv_mode: backend.kv_mode(),
            capacity: backend.capacity(),
            has_snapshots,
        }
    }
}

enum TpRankCmd {
    Forward {
        input: TpStageInput,
        n_toks: usize,
        kv_mode: Arc<OwnedKvAddressing>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        reply: SyncSender<Result<()>>,
    },
    ReadLogits {
        rows: usize,
        reply: SyncSender<Result<Vec<f32>>>,
    },
    ReadArgmax {
        rows: usize,
        reply: SyncSender<Result<Vec<u32>>>,
    },
    ReadArgmaxOne {
        reply: SyncSender<Result<u32>>,
    },
    ReadHiddenBf16 {
        n_toks: usize,
        reply: SyncSender<Result<Vec<u8>>>,
    },
    ResetSlot {
        slot: usize,
        reply: SyncSender<Result<()>>,
    },
    SaveSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    RestoreSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    EvictSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    Shutdown,
}

fn save_rank_snapshot(
    backend: &mut CudaDecoderBackend,
    snapshots: &mut HashMap<(usize, u64), SwaPrefixSnapshot>,
    slot: usize,
    snap_id: u64,
) -> Result<()> {
    let (swa_layers, swa_slot_bytes) = backend.swa_snapshot_layout(slot);
    let mamba_bytes = backend.mamba_snapshot_layout(slot);
    if (swa_layers == 0 || swa_slot_bytes == 0) && mamba_bytes.is_empty() {
        return Ok(());
    }
    let mut swa_k = Vec::with_capacity(swa_layers);
    let mut swa_v = Vec::with_capacity(swa_layers);
    for _ in 0..swa_layers {
        swa_k.push(vec![0u8; swa_slot_bytes]);
        swa_v.push(vec![0u8; swa_slot_bytes]);
    }
    let mut mamba_conv = Vec::with_capacity(mamba_bytes.len());
    let mut mamba_ssm = Vec::with_capacity(mamba_bytes.len());
    for &(c_b, s_b) in &mamba_bytes {
        mamba_conv.push(vec![0u8; c_b]);
        mamba_ssm.push(vec![0u8; s_b]);
    }
    let mut snap = SwaPrefixSnapshot {
        tokens: Vec::new(),
        swa_k,
        swa_v,
        mamba_conv,
        mamba_ssm,
        dflash_k: Vec::new(),
        dflash_v: Vec::new(),
        remote_snap_id: snap_id,
    };
    backend.copy_swa_snapshot_to_host(slot, &mut snap)?;
    snapshots.insert((slot, snap_id), snap);
    Ok(())
}

fn restore_rank_snapshot(
    backend: &mut CudaDecoderBackend,
    snapshots: &HashMap<(usize, u64), SwaPrefixSnapshot>,
    rank: usize,
    slot: usize,
    snap_id: u64,
) -> Result<()> {
    let (swa_layers, swa_slot_bytes) = backend.swa_snapshot_layout(slot);
    let mamba_bytes = backend.mamba_snapshot_layout(slot);
    if (swa_layers == 0 || swa_slot_bytes == 0) && mamba_bytes.is_empty() {
        return Ok(());
    }
    let snap = snapshots.get(&(slot, snap_id)).with_context(|| {
        format!("missing CUDA TP rank {rank} snapshot (slot={slot}, snap_id={snap_id})")
    })?;
    backend.restore_swa_snapshot_from_host(slot, snap)
}

fn run_tp_rank_loop(
    rank: usize,
    mut backend: CudaDecoderBackend,
    cmd_rx: &mpsc::Receiver<TpRankCmd>,
) {
    let mut snapshots: HashMap<(usize, u64), SwaPrefixSnapshot> = HashMap::new();
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            TpRankCmd::Forward {
                input,
                n_toks,
                kv_mode,
                compute_logits,
                all_rows_logits,
                run_argmax,
                reply,
            } => {
                let res = backend.forward_hidden_chunk(
                    input.as_borrowed(),
                    n_toks,
                    kv_mode.as_borrowed(),
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                );
                let _ = reply.send(res);
            }
            TpRankCmd::ReadLogits { rows, reply } => {
                let _ = reply.send(backend.read_logits(rows));
            }
            TpRankCmd::ReadArgmax { rows, reply } => {
                let _ = reply.send(backend.read_argmax(rows));
            }
            TpRankCmd::ReadArgmaxOne { reply } => {
                let _ = reply.send(backend.read_argmax_one());
            }
            TpRankCmd::ReadHiddenBf16 { n_toks, reply } => {
                let bytes = n_toks * backend.arch_spec().hidden * 2;
                let mut buf = vec![0u8; bytes];
                let res = backend.read_hidden_bf16(n_toks, &mut buf).map(|()| buf);
                let _ = reply.send(res);
            }
            TpRankCmd::ResetSlot { slot, reply } => {
                snapshots.retain(|&(s, _), _| s != slot);
                backend.on_slot_reset(slot);
                let _ = reply.send(Ok(()));
            }
            TpRankCmd::SaveSnapshot {
                slot,
                snap_id,
                reply,
            } => {
                let res = save_rank_snapshot(&mut backend, &mut snapshots, slot, snap_id);
                let _ = reply.send(res);
            }
            TpRankCmd::RestoreSnapshot {
                slot,
                snap_id,
                reply,
            } => {
                let res = restore_rank_snapshot(&mut backend, &snapshots, rank, slot, snap_id);
                let _ = reply.send(res);
            }
            TpRankCmd::EvictSnapshot {
                slot,
                snap_id,
                reply,
            } => {
                snapshots.remove(&(slot, snap_id));
                backend.on_snapshot_evicted(slot, snap_id);
                let _ = reply.send(Ok(()));
            }
            TpRankCmd::Shutdown => {
                let _ = backend.synchronize_stream();
                break;
            }
        }
    }
}

struct TpRankWorker {
    cmd_tx: Option<SyncSender<TpRankCmd>>,
    join: Option<JoinHandle<()>>,
}

fn shutdown_workers(workers: &mut [TpRankWorker]) {
    for worker in &mut *workers {
        if let Some(tx) = worker.cmd_tx.take() {
            let _ = tx.send(TpRankCmd::Shutdown);
        }
    }
    for worker in workers {
        if let Some(join) = worker.join.take() {
            let _ = join.join();
        }
    }
}

/// Same-node multi-GPU NVIDIA CUDA Tensor-Parallel [`DecoderBackend`].
///
/// Spawns one dedicated OS worker thread per GPU rank (`2..=8` GPUs), each owning a sharded
/// [`CudaDecoderBackend`] pinned to its CUDA device and sharing an [`Arc<TpCudaComm>`] for
/// one-shot P2P (or host-pinned fallback) BF16 AllReduce across every attention `o_proj` and
/// FFN `down_proj` / MoE combine.
pub struct TpCudaDecoderBackend {
    spec: DecoderArchSpec,
    stage: StageRange,
    devices: Vec<usize>,
    device_summary: String,
    total_weight_bytes: usize,
    max_batch_limit: usize,
    kv_mode: DecoderKvMode,
    capacity: usize,
    has_any_snapshots: bool,
    next_snap_id: u64,
    ranks: Vec<TpRankWorker>,
    tp_comm: Arc<TpCudaComm>,
}

/// Complete same-node multi-GPU NVIDIA CUDA Tensor-Parallel decoder runtime.
pub type GenericTpCudaDecoderModel = GenericDecoderEngine<TpCudaDecoderBackend>;

impl GenericTpCudaDecoderModel {
    /// Loads a dense Hugging Face checkpoint sharded across `devices` (`2..=8` CUDA GPUs) with
    /// BF16 KV cache.
    pub fn load(
        model_dir: impl AsRef<Path>,
        devices: &[usize],
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        Self::load_with_options(
            model_dir,
            devices,
            DecoderLoadOptions::bf16(capacity, max_batch),
        )
    }

    /// Loads a dense Hugging Face checkpoint sharded across `devices` (`2..=8` CUDA GPUs) with
    /// explicit [`DecoderLoadOptions`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        devices: &[usize],
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_CUDA_BATCH);
        let backend = TpCudaDecoderBackend::load(model_dir.as_ref(), devices, opts)?;
        let cap = backend.capacity();
        Self::from_backend(backend, cap, max_batch, DEFAULT_DECODER_PREFILL_CHUNK)
    }
}

impl TpCudaDecoderBackend {
    /// Loads a dense Hugging Face checkpoint across `devices` (`2..=8` distinct CUDA GPUs),
    /// probing and enabling a full pairwise P2P mesh, initializing `TpCudaComm`, and spawning
    /// parallel per-rank loader/executor threads.
    #[expect(
        clippy::too_many_lines,
        reason = "validates TP geometry, opens GPUs, probes P2P mesh, builds TpCudaComm, and spawns parallel rank threads"
    )]
    pub fn load(model_dir: &Path, devices: &[usize], opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let world_size = devices.len();
        ensure!(
            (2..=MAX_TP_WORLD_SIZE).contains(&world_size),
            "CUDA tensor parallelism requires 2..={MAX_TP_WORLD_SIZE} devices (got {world_size})"
        );
        let mut unique = BTreeSet::new();
        for &ord in devices {
            ensure!(
                unique.insert(ord),
                "CUDA tensor parallelism requires distinct device ordinals (duplicate GPU {ord})"
            );
        }
        ensure!(
            opts.dflash_dir.is_none(),
            "DFlash-2 speculative drafter is not yet supported with CUDA tensor parallelism"
        );

        let full_spec = load_and_validate_dense_gqa_spec(model_dir)?;
        let stage = resolve_stage(&full_spec, opts.stage)?;
        // Fail fast before opening GPU contexts if the architecture cannot be sharded across
        // `world_size` ranks (e.g. Mamba-2 or indivisible attention/FFN dimensions).
        let _ = full_spec.shard_for_tp(TpShard {
            rank: 0,
            world_size,
        })?;

        let mut gpus = Vec::with_capacity(world_size);
        for &ord in devices {
            gpus.push(Gpu::new(ord).with_context(|| format!("opening CUDA device {ord} for TP"))?);
        }

        let mut p2p_enabled = true;
        for (i, src_gpu) in gpus.iter().enumerate() {
            for (j, dst_gpu) in gpus.iter().enumerate() {
                if i == j {
                    continue;
                }
                match src_gpu.enable_peer_access(dst_gpu) {
                    Ok(true) => {}
                    Ok(false) => {
                        p2p_enabled = false;
                    }
                    Err(e) => {
                        eprintln!(
                            "[tp-cuda] P2P enable GPU {} -> GPU {} failed ({e:#}); falling back to MappedHost/HostPinned AllReduce",
                            src_gpu.ordinal(),
                            dst_gpu.ordinal()
                        );
                        p2p_enabled = false;
                    }
                }
            }
        }

        let max_chunk = DEFAULT_DECODER_PREFILL_CHUNK;
        let max_elems = max_chunk
            .checked_mul(full_spec.hidden)
            .context("TP communicator element count overflow")?;
        let streams: Vec<Arc<CudaStream>> = gpus.iter().map(|g| Arc::clone(g.stream())).collect();
        let tp_comm = Arc::new(TpCudaComm::new(&streams, max_elems, p2p_enabled)?);

        let mut workers: Vec<TpRankWorker> = Vec::with_capacity(world_size);
        let mut init_rxs = Vec::with_capacity(world_size);
        let capacity_opt = opts.capacity;
        let max_batch_opt = opts.max_batch;
        let kv_mode_opt = opts.kv_mode;
        let stage_opt = opts.stage;
        let dense_quant_opt = opts.dense_quant;
        let lm_head_quant_opt = opts.lm_head_quant;
        let max_layers_opt = opts.max_layers;

        for (rank, gpu) in gpus.into_iter().enumerate() {
            let dev_ord = devices[rank];
            let (cmd_tx, cmd_rx) = mpsc::sync_channel::<TpRankCmd>(4);
            let (init_tx, init_rx) = mpsc::sync_channel::<Result<TpRankInfo>>(1);
            let model_dir_owned = model_dir.to_path_buf();
            let tp_comm_c = Arc::clone(&tp_comm);
            let thread_name = format!("siphon-tp-r{rank}-gpu{dev_ord}");

            let join = match thread::Builder::new().name(thread_name).spawn(move || {
                let load_res = (|| -> Result<CudaDecoderBackend> {
                    gpu.context().bind_to_thread().with_context(|| {
                        format!("binding CUDA device {dev_ord} on TP rank {rank}")
                    })?;
                    let rank_opts = DecoderLoadOptions {
                        capacity: capacity_opt,
                        max_batch: max_batch_opt,
                        kv_mode: kv_mode_opt,
                        dflash_dir: None,
                        device_ordinal: dev_ord,
                        stage: stage_opt,
                        lora_dir: None,
                        lora_scale: 1.0,
                        dense_quant: dense_quant_opt,
                        lm_head_quant: lm_head_quant_opt,
                        max_layers: max_layers_opt,
                    };
                    let tp = TpShard { rank, world_size };
                    CudaDecoderBackend::load_tp_rank(
                        &model_dir_owned,
                        rank_opts,
                        gpu,
                        tp,
                        tp_comm_c,
                    )
                })();
                match load_res {
                    Ok(backend) => {
                        let info = TpRankInfo::from_backend(&backend, dev_ord);
                        if init_tx.send(Ok(info)).is_err() {
                            let _ = backend.synchronize_stream();
                            return;
                        }
                        run_tp_rank_loop(rank, backend, &cmd_rx);
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                }
            }) {
                Ok(j) => j,
                Err(e) => {
                    shutdown_workers(&mut workers);
                    return Err(e).with_context(|| format!("spawning CUDA TP rank {rank} thread"));
                }
            };
            workers.push(TpRankWorker {
                cmd_tx: Some(cmd_tx),
                join: Some(join),
            });
            init_rxs.push(init_rx);
        }

        let mut infos = Vec::with_capacity(world_size);
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, init_rx) in init_rxs.into_iter().enumerate() {
            match init_rx.recv() {
                Ok(Ok(info)) => infos.push(info),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e.context(format!(
                            "loading CUDA TP rank {rank} on GPU {}",
                            devices[rank]
                        )));
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow!(
                            "CUDA TP rank {rank} loader thread on GPU {} exited before completing init",
                            devices[rank]
                        ));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            shutdown_workers(&mut workers);
            return Err(err);
        }

        let total_weight_bytes = infos
            .iter()
            .fold(0usize, |acc, i| acc.saturating_add(i.total_weight_bytes));
        let max_batch_limit = infos
            .iter()
            .map(|i| i.max_batch_limit)
            .min()
            .unwrap_or(MAX_GENERIC_CUDA_BATCH)
            .max(1);
        let kv_mode = if infos.iter().any(|i| i.kv_mode == DecoderKvMode::Nvfp4) {
            DecoderKvMode::Nvfp4
        } else {
            DecoderKvMode::Bf16
        };
        let capacity = infos
            .iter()
            .map(|i| i.capacity)
            .min()
            .unwrap_or(opts.capacity);
        let has_any_snapshots = infos.iter().any(|i| i.has_snapshots);
        let mode_label = tp_comm.comm_kind().label();
        let dev_parts: Vec<String> = infos
            .iter()
            .map(|i| format!("GPU{}:{}", i.device_ordinal, i.device_name))
            .collect();
        let device_summary = format!(
            "CUDA TPx{world_size} [{mode_label}] ({})",
            dev_parts.join(", ")
        );

        Ok(Self {
            spec: full_spec,
            stage,
            devices: devices.to_vec(),
            device_summary,
            total_weight_bytes,
            max_batch_limit,
            kv_mode,
            capacity,
            has_any_snapshots,
            next_snap_id: 1,
            ranks: workers,
            tp_comm,
        })
    }

    /// Number of tensor-parallel GPU ranks.
    #[inline]
    #[must_use]
    pub fn world_size(&self) -> usize {
        self.ranks.len()
    }

    /// Returns `true` when GPU-direct P2P AllReduce is active (as opposed to host-pinned fallback).
    #[inline]
    #[must_use]
    pub fn is_p2p(&self) -> bool {
        self.tp_comm.is_p2p()
    }

    /// Configured global KV token capacity.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// CUDA device ordinals participating in this tensor-parallel group.
    #[inline]
    #[must_use]
    pub fn devices(&self) -> &[usize] {
        &self.devices
    }

    fn send_rank0(&self, cmd: TpRankCmd) -> Result<()> {
        let tx = self
            .ranks
            .first()
            .and_then(|w| w.cmd_tx.as_ref())
            .context("CUDA TP rank 0 worker is not running")?;
        tx.send(cmd)
            .map_err(|_| anyhow!("CUDA TP rank 0 worker channel closed"))
    }

    fn broadcast_unit<F>(&self, mut make_cmd: F) -> Result<()>
    where
        F: FnMut(SyncSender<Result<()>>) -> TpRankCmd,
    {
        let mut replies = Vec::with_capacity(self.ranks.len());
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, worker) in self.ranks.iter().enumerate() {
            let (tx, rx) = mpsc::sync_channel(1);
            let cmd = make_cmd(tx);
            if let Some(cmd_tx) = worker.cmd_tx.as_ref() {
                if cmd_tx.send(cmd).is_ok() {
                    replies.push((rank, rx));
                } else if first_err.is_none() {
                    first_err = Some(anyhow!("CUDA TP rank {rank} worker channel closed"));
                }
            } else if first_err.is_none() {
                first_err = Some(anyhow!("CUDA TP rank {rank} worker already shut down"));
            }
        }

        for (rank, rx) in replies {
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e.context(format!("CUDA TP rank {rank} failed")));
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow!("CUDA TP rank {rank} worker exited unexpectedly"));
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for TpCudaDecoderBackend {
    fn drop(&mut self) {
        shutdown_workers(&mut self.ranks);
    }
}

impl DecoderBackend for TpCudaDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "generic_decoder_tp_cuda"
    }

    fn device_name(&self) -> String {
        self.device_summary.clone()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        self.max_batch_limit
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    fn has_remote_snapshots(&self) -> bool {
        self.has_any_snapshots
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_hidden_chunk(
            StageInput::Tokens(tokens),
            tokens.len(),
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
        )
    }

    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let owned_input = TpStageInput::from_borrowed(input);
        let owned_kv = Arc::new(OwnedKvAddressing::from_borrowed(kv_mode));
        self.broadcast_unit(|reply| TpRankCmd::Forward {
            input: owned_input.clone(),
            n_toks,
            kv_mode: Arc::clone(&owned_kv),
            compute_logits,
            all_rows_logits,
            run_argmax,
            reply,
        })
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let expected = n_toks * self.spec.hidden * 2;
        ensure!(
            dst.len() == expected,
            "read_hidden_bf16 dst len {} != expected {expected}",
            dst.len()
        );
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_rank0(TpRankCmd::ReadHiddenBf16 { n_toks, reply: tx })?;
        let bytes = rx
            .recv()
            .context("CUDA TP rank 0 exited before replying to ReadHiddenBf16")??;
        ensure!(
            bytes.len() == expected,
            "CUDA TP rank 0 ReadHiddenBf16 len {} != expected {expected}",
            bytes.len()
        );
        dst.copy_from_slice(&bytes);
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        ensure!(self.stage.has_lm_head, "CUDA TP stage has no lm_head");
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_rank0(TpRankCmd::ReadLogits { rows, reply: tx })?;
        rx.recv()
            .context("CUDA TP rank 0 exited before replying to ReadLogits")?
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(self.stage.has_lm_head, "CUDA TP stage has no lm_head");
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_rank0(TpRankCmd::ReadArgmax { rows, reply: tx })?;
        rx.recv()
            .context("CUDA TP rank 0 exited before replying to ReadArgmax")?
    }

    fn read_argmax_one(&self) -> Result<u32> {
        ensure!(self.stage.has_lm_head, "CUDA TP stage has no lm_head");
        let (tx, rx) = mpsc::sync_channel(1);
        self.send_rank0(TpRankCmd::ReadArgmaxOne { reply: tx })?;
        rx.recv()
            .context("CUDA TP rank 0 exited before replying to ReadArgmaxOne")?
    }

    fn on_slot_reset(&mut self, slot: usize) {
        let _ = self.broadcast_unit(|reply| TpRankCmd::ResetSlot { slot, reply });
    }

    fn on_snapshot_evicted(&mut self, slot: usize, snap_id: u64) {
        if snap_id == 0 || !self.has_any_snapshots {
            return;
        }
        let _ = self.broadcast_unit(|reply| TpRankCmd::EvictSnapshot {
            slot,
            snap_id,
            reply,
        });
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        if !self.has_any_snapshots {
            return Ok(());
        }
        let snap_id = self.next_snap_id;
        self.next_snap_id = self.next_snap_id.wrapping_add(1).max(1);
        self.broadcast_unit(|reply| TpRankCmd::SaveSnapshot {
            slot,
            snap_id,
            reply,
        })?;
        snap.remote_snap_id = snap_id;
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        if !self.has_any_snapshots {
            return Ok(());
        }
        ensure!(
            snap.remote_snap_id != 0,
            "cannot restore CUDA TP prefix snapshot with remote_snap_id == 0"
        );
        self.broadcast_unit(|reply| TpRankCmd::RestoreSnapshot {
            slot,
            snap_id: snap.remote_snap_id,
            reply,
        })
    }
}
