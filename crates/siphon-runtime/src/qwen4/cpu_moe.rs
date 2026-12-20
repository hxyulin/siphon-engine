//! Persistent CPU SIMD worker pool (AVX-512 BF16 with AVX2 + FMA fallback) for host-offloaded
//! Qwen 4 NVFP4 routed MoE experts.
//!
//! Synchronizes with the B=1 GPU decode CUDA graph via a cacheable pinned [`HostMapped`] doorbell
//! struct (`st.release.sys` / `ld.acquire.sys`), running all (or a configurable split of) top-K
//! routed experts directly from host RAM in parallel with GPU `shared_expert`.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use siphon::qwen4::Qwen4Config;

use crate::gpu::HostMapped;
#[cfg(has_cpu_moe_avx512)]
use crate::qwen4::weights::Qwen4RoutedExperts;
use crate::qwen4::weights::Qwen4Weights;

#[cfg(has_cpu_moe_avx512)]
mod ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    pub(super) struct CpuMoeLayerDesc {
        pub gate_w: *const u8,
        pub gate_s: *const u8,
        pub gate_s2: *const f32,
        pub up_w: *const u8,
        pub up_s: *const u8,
        pub up_s2: *const f32,
        pub down_w: *const u8,
        pub down_s: *const u8,
        pub down_s2: *const f32,
        pub num_experts: u32,
        pub inter: u32,
        pub hidden: u32,
    }

    unsafe extern "C" {
        pub(super) fn siphon_cpu_moe_supported() -> i32;
        pub(super) fn siphon_cpu_moe_isa_name(handle: *const c_void) -> *const c_char;
        pub(super) fn siphon_cpu_moe_doorbell_bytes() -> usize;
        pub(super) fn siphon_cpu_moe_create(
            doorbell_ptr: *mut c_void,
            layers: *const CpuMoeLayerDesc,
            num_layers: u32,
            requested_threads: i32,
        ) -> *mut c_void;
        pub(super) fn siphon_cpu_moe_num_threads(handle: *const c_void) -> i32;
        pub(super) fn siphon_cpu_moe_destroy(handle: *mut c_void);
    }
}

/// Returns `true` if this host supports CPU SIMD MoE offloading (AVX-512 BF16 or AVX2 + FMA)
/// at runtime.
#[must_use]
pub fn cpu_moe_supported() -> bool {
    #[cfg(has_cpu_moe_avx512)]
    {
        // SAFETY: pure CPUID feature query with no preconditions.
        unsafe { ffi::siphon_cpu_moe_supported() != 0 }
    }
    #[cfg(not(has_cpu_moe_avx512))]
    {
        false
    }
}

/// Backward-compatible alias for [`cpu_moe_supported`] (returns `true` for AVX-512 BF16 or
/// AVX2 + FMA).
#[must_use]
pub fn cpu_moe_avx512_supported() -> bool {
    cpu_moe_supported()
}

/// Returns the active CPU SIMD ISA label (`"avx512-bf16"`, `"avx2-fma"`, or `"none"`).
#[must_use]
pub fn cpu_moe_isa_name() -> &'static str {
    #[cfg(has_cpu_moe_avx512)]
    {
        // SAFETY: returns a static NUL-terminated ASCII string literal.
        let ptr = unsafe { ffi::siphon_cpu_moe_isa_name(std::ptr::null()) };
        if ptr.is_null() {
            "none"
        } else {
            // SAFETY: pointer refers to a static string literal in `cpu_moe_avx512.cpp`.
            unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_str()
                .unwrap_or("none")
        }
    }
    #[cfg(not(has_cpu_moe_avx512))]
    {
        "none"
    }
}

/// Persistent CPU AVX-512 MoE execution engine bound to one [`Qwen4Model`]'s host-offloaded
/// NVFP4 layers.
///
/// # Drop ordering
///
/// Must be dropped **before** the [`Qwen4Weights`] whose [`HostMapped`] weight buffers its worker
/// threads read. `Drop` first synchronizes the CUDA stream and joins every worker thread before
/// releasing the doorbell and scale tables.
pub(crate) struct CpuMoeRuntime {
    stream: Arc<CudaStream>,
    doorbell: HostMapped<u8>,
    seq_counter: CudaSlice<u32>,
    #[expect(
        dead_code,
        reason = "owns host copies of per-expert outer scales referenced by the C++ worker pool"
    )]
    s2_storage: Vec<Vec<f32>>,
    layer_enabled: Vec<bool>,
    cpu_slots: usize,
    num_threads: usize,
    isa: &'static str,
    #[cfg(has_cpu_moe_avx512)]
    handle: *mut std::ffi::c_void,
}

// SAFETY: `handle` is an opaque thread-safe C++ pool pointer only destroyed in `Drop` after
// joining all worker threads.
unsafe impl Send for CpuMoeRuntime {}

impl std::fmt::Debug for CpuMoeRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuMoeRuntime")
            .field(
                "enabled_layers",
                &self.layer_enabled.iter().filter(|&&b| b).count(),
            )
            .field("cpu_slots", &self.cpu_slots)
            .field("num_threads", &self.num_threads)
            .field("isa", &self.isa)
            .finish_non_exhaustive()
    }
}

impl CpuMoeRuntime {
    /// Initializes the persistent AVX-512 worker pool for all host-offloaded NVFP4 layers in
    /// `weights`. Returns `Ok(None)` if no layers are eligible.
    ///
    /// # Errors
    ///
    /// Returns an error if the CPU does not support AVX-512 BF16, memory mapping fails, or the
    /// worker thread pool cannot be created.
    #[cfg(has_cpu_moe_avx512)]
    #[expect(
        clippy::too_many_lines,
        reason = "collects host pointers and scale tables across layers and initializes the C++ worker pool"
    )]
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        config: &Qwen4Config,
        weights: &Qwen4Weights,
    ) -> anyhow::Result<Option<Self>> {
        use std::ffi::c_void;
        use std::ptr;

        use anyhow::{Context, bail, ensure};

        ensure!(
            cpu_moe_supported(),
            "CPU SIMD MoE offload requested, but this host CPU lacks AVX-512 BF16 and AVX2 + FMA support"
        );
        let inter = config.moe_intermediate_size;
        let hidden = config.hidden_size;
        let top_k = config.num_experts_per_tok;
        ensure!(
            inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && inter <= 2048
                && hidden <= 4096
                && top_k <= 16,
            "unsupported Qwen4 MoE dimensions for CPU SIMD offload: hidden={hidden}, inter={inter}, top_k={top_k}"
        );

        let cpu_slots = weights.offload_mode.resolve_cpu_slots(top_k);
        if cpu_slots == 0 {
            return Ok(None);
        }

        let offload_count = weights.offloaded_expert_layers();
        let first_offload_layer = weights.layers.len().saturating_sub(offload_count);

        let mut layer_enabled = Vec::with_capacity(weights.layers.len());
        let mut s2_storage: Vec<Vec<f32>> = Vec::new();
        let mut descs = Vec::with_capacity(weights.layers.len());

        // Pre-reserve so Vec reallocations never invalidate raw pointers into inner Vecs (each
        // inner Vec has a stable heap buffer, so pointers into `v.as_ptr()` stay valid as long
        // as `s2_storage` keeps owning every inner `Vec<f32>`).
        let mut eligible = 0usize;
        for (layer_idx, lw) in weights.layers.iter().enumerate() {
            let allow_cpu =
                weights
                    .offload_mode
                    .layer_uses_cpu(layer_idx, first_offload_layer, offload_count);
            if allow_cpu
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
                } = &lw.moe.routed
                && let (Some(gw), Some(gs), Some(uw), Some(us), Some(dw), Some(ds)) = (
                    gate_w.host_ptr(),
                    gate_s.host_ptr(),
                    up_w.host_ptr(),
                    up_s.host_ptr(),
                    down_w.host_ptr(),
                    down_s.host_ptr(),
                )
            {
                let g_s2 = stream
                    .clone_dtoh(gate_s2)
                    .context("copying gate_s2 to host for CPU MoE")?;
                let u_s2 = stream
                    .clone_dtoh(up_s2)
                    .context("copying up_s2 to host for CPU MoE")?;
                let d_s2 = stream
                    .clone_dtoh(down_s2)
                    .context("copying down_s2 to host for CPU MoE")?;
                let g_s2_ptr = g_s2.as_ptr();
                let u_s2_ptr = u_s2.as_ptr();
                let d_s2_ptr = d_s2.as_ptr();
                s2_storage.push(g_s2);
                s2_storage.push(u_s2);
                s2_storage.push(d_s2);
                descs.push(ffi::CpuMoeLayerDesc {
                    gate_w: gw,
                    gate_s: gs,
                    gate_s2: g_s2_ptr,
                    up_w: uw,
                    up_s: us,
                    up_s2: u_s2_ptr,
                    down_w: dw,
                    down_s: ds,
                    down_s2: d_s2_ptr,
                    num_experts: u32::try_from(config.num_experts)?,
                    inter: u32::try_from(inter)?,
                    hidden: u32::try_from(hidden)?,
                });
                layer_enabled.push(true);
                eligible += 1;
            } else {
                descs.push(ffi::CpuMoeLayerDesc {
                    gate_w: ptr::null(),
                    gate_s: ptr::null(),
                    gate_s2: ptr::null(),
                    up_w: ptr::null(),
                    up_s: ptr::null(),
                    up_s2: ptr::null(),
                    down_w: ptr::null(),
                    down_s: ptr::null(),
                    down_s2: ptr::null(),
                    num_experts: 0,
                    inter: 0,
                    hidden: 0,
                });
                layer_enabled.push(false);
            }
        }

        if eligible == 0 {
            return Ok(None);
        }

        // SAFETY: pure sizeof query.
        let doorbell_bytes = unsafe { ffi::siphon_cpu_moe_doorbell_bytes() };
        let mut doorbell = HostMapped::<u8>::alloc_zeros(stream, doorbell_bytes)?;
        let seq_counter = stream.alloc_zeros::<u32>(1)?;

        // SAFETY: `doorbell.host_mut_ptr()` is 4096-byte aligned and owns `doorbell_bytes`
        // zero-initialized cacheable pinned memory; `descs` contains valid host pointers owned by
        // `weights` and `s2_storage`, both of which outlive the returned pool handle.
        let handle = unsafe {
            ffi::siphon_cpu_moe_create(
                doorbell.host_mut_ptr().cast::<c_void>(),
                descs.as_ptr(),
                u32::try_from(descs.len())?,
                0,
            )
        };
        if handle.is_null() {
            bail!("failed to create CPU SIMD MoE worker pool");
        }
        // SAFETY: `handle` is non-null and owned by us.
        let num_threads =
            usize::try_from(unsafe { ffi::siphon_cpu_moe_num_threads(handle) }).unwrap_or(1);
        // SAFETY: returns a static NUL-terminated ASCII string literal for `handle`.
        let isa_ptr = unsafe { ffi::siphon_cpu_moe_isa_name(handle) };
        let isa = if isa_ptr.is_null() {
            "unknown"
        } else {
            // SAFETY: pointer refers to a static string literal in `cpu_moe_avx512.cpp`.
            unsafe { std::ffi::CStr::from_ptr(isa_ptr) }
                .to_str()
                .unwrap_or("unknown")
        };

        Ok(Some(Self {
            stream: Arc::clone(stream),
            doorbell,
            seq_counter,
            s2_storage,
            layer_enabled,
            cpu_slots,
            num_threads,
            isa,
            handle,
        }))
    }

    /// Fallback stub on non-Linux or non-x86_64 platforms.
    ///
    /// # Errors
    ///
    /// Always returns an error when CPU AVX-512 offload is requested on unsupported hosts.
    #[cfg(not(has_cpu_moe_avx512))]
    pub(crate) fn new(
        _stream: &Arc<CudaStream>,
        _config: &Qwen4Config,
        _weights: &Qwen4Weights,
    ) -> anyhow::Result<Option<Self>> {
        anyhow::bail!("CPU AVX-512 MoE offload is only supported on Linux x86_64 hosts")
    }

    /// Returns `true` if `layer` is configured for CPU AVX-512 execution.
    #[must_use]
    pub(crate) fn is_layer_enabled(&self, layer: usize) -> bool {
        self.layer_enabled.get(layer).copied().unwrap_or(false)
    }

    /// Number of offloaded layers enabled in the host CPU SIMD pool.
    #[must_use]
    pub(crate) fn enabled_layers(&self) -> usize {
        self.layer_enabled.iter().filter(|&&b| b).count()
    }

    /// Number of top-K slots dispatched to the CPU per offloaded layer (`1..=top_k`).
    #[must_use]
    pub(crate) const fn cpu_slots(&self) -> usize {
        self.cpu_slots
    }

    /// Number of active CPU worker threads.
    #[must_use]
    pub(crate) const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Active CPU SIMD backend label (`"avx512-bf16"` or `"avx2-fma"`).
    #[must_use]
    pub(crate) const fn isa(&self) -> &'static str {
        self.isa
    }

    /// Device-accessible slice of the cacheable pinned doorbell struct.
    #[must_use]
    pub(crate) fn doorbell_device(&self) -> &CudaSlice<u8> {
        self.doorbell.slice()
    }

    /// Device-side monotonically incrementing request sequence counter.
    #[must_use]
    pub(crate) const fn seq_counter(&self) -> &CudaSlice<u32> {
        &self.seq_counter
    }

    /// Mutable borrows of both the device sequence counter and device-mapped doorbell buffer.
    #[must_use]
    pub(crate) fn seq_and_doorbell_mut(&mut self) -> (&mut CudaSlice<u32>, &mut CudaSlice<u8>) {
        (&mut self.seq_counter, self.doorbell.slice_mut())
    }
}

impl Drop for CpuMoeRuntime {
    fn drop(&mut self) {
        // Ensure no in-flight GPU kernel is still waiting on `doorbell->done_seq` before
        // stopping the CPU worker pool.
        let _ = self.stream.synchronize();
        #[cfg(has_cpu_moe_avx512)]
        if !self.handle.is_null() {
            // SAFETY: `handle` was allocated by `siphon_cpu_moe_create` and is destroyed once.
            unsafe { ffi::siphon_cpu_moe_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
