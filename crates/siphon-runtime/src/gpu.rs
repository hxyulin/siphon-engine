use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap},
    env,
    ffi::c_void,
    fmt,
    hash::Hash,
    mem::{ManuallyDrop, align_of, size_of},
    ops::{Deref, DerefMut},
    ptr,
    sync::{Arc, RwLock},
};

use anyhow::{Context as _, ensure};
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream,
        CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PinnedHostSlice,
        ValidAsZeroBits, sys,
    },
    nvrtc::Ptx,
};

/// The default build-time CUDA target (`SIPHON_CUDA_ARCH`, e.g. `sm_120a` or `sm_89`).
///
/// Used as the strict target under `--features aot-embed` and as the fallback when no live GPU
/// has been probed yet; in default JIT mode [`GpuArchCaps`] dynamically adapts to the active GPU.
const KERNEL_ARCH: &str = env!("SIPHON_CUDA_ARCH");

/// Build-time default for whether block-scaled tensor-core MMA is enabled.
///
/// Prefer [`runtime_block_scaled_mma`] or [`Gpu::arch_caps`] in runtime code so a single
/// JIT-enabled binary adapts seamlessly across Ada (`sm_89`), Ampere (`sm_80`/`sm_86`), and
/// Blackwell (`sm_120a`) GPUs.
pub const BLOCK_SCALED_MMA: bool = !cfg!(sm89);

/// Runtime CUDA architecture capabilities queried from the active GPU.
///
/// In default JIT mode, a single `siphon` binary inspects the live GPU's compute capability and
/// hardware cluster support at startup, selects matching kernel dispatch paths at runtime, and
/// JIT-compiles cubins for that exact architecture via Laminar + in-process NVRTC.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent runtime CUDA hardware capability flags"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArchCaps {
    /// CUDA compute capability major version (e.g. `12` for Blackwell, `8` for Ada/Ampere).
    pub cc_major: i32,
    /// CUDA compute capability minor version (e.g. `0` for `sm_120`, `9` for `sm_89`).
    pub cc_minor: i32,
    /// True when running on pre-Blackwell architectures (`cc < 12.0`: Ada/Ampere/Hopper path).
    pub sm89_mode: bool,
    /// True on Blackwell `sm_120+` GPUs with hardware block-scaled MMA and TMA warp-spec kernels.
    pub block_scaled_mma: bool,
    /// True when non-portable 16-block clusters are enabled (GB202 dies unless `SIPHON_CLUSTER16=0`).
    pub cluster16: bool,
    /// True when using the portable cuBLASLt dense GEMM fallback.
    pub cublas_fallback: bool,
    /// True when `--use_fast_math` is enabled (`SIPHON_FAST_MATH=1` or build-time `fast_math`).
    pub fast_math: bool,
}

/// Alias for [`GpuArchCaps`].
pub type RuntimeArchCaps = GpuArchCaps;

impl GpuArchCaps {
    /// Constructs runtime capabilities from a canonical CUDA `sm_*` architecture string and GPU
    /// device name (pure helper shared by live CUDA context detection, `nvidia-smi` pre-probing,
    /// and unit tests).
    #[must_use]
    pub fn from_arch_and_name(
        arch: &str,
        name: &str,
        cluster16_override: Option<bool>,
        fast_math: bool,
    ) -> Self {
        let (cc_major, cc_minor) = parse_cc_from_arch(arch);
        // Only sm_120* / sm_121* support sm_120a-style `mma.sync.kind::mxf4nvf4.block_scale`.
        // Ampere (sm_80/sm_86), Ada (sm_89), Hopper (sm_90a), and Datacenter Blackwell
        // (sm_100a/sm_103a) all stay in `sm89_mode = true` until tcgen05 NVFP4 kernels land.
        let sm89_mode = !(arch.starts_with("sm_120") || arch.starts_with("sm_121"));
        let cluster16 = if sm89_mode || arch.starts_with("sm_121") {
            false
        } else {
            cluster16_override.unwrap_or_else(|| gpu_name_supports_cluster16(name))
        };
        let cublas_fallback = !matches!(
            arch,
            "sm_120a" | "sm_121a" | "sm_100a" | "sm_103a" | "sm_90a" | "sm_89" | "sm_86" | "sm_80"
        );
        Self {
            cc_major,
            cc_minor,
            sm89_mode,
            block_scaled_mma: !sm89_mode,
            cluster16,
            cublas_fallback,
            fast_math,
        }
    }

    /// True when the GPU supports Programmatic Dependent Launch (`griddepcontrol`, `sm_90a+`).
    ///
    /// Cleanly `false` on Ampere (`sm_80`/`sm_86`) and Ada (`sm_89`).
    #[must_use]
    pub const fn supports_pdl(self) -> bool {
        self.cc_major >= 9
    }

    /// True when the GPU has hardware FP8 Tensor Cores (`sm_89+`).
    ///
    /// Cleanly `false` on Ampere (`sm_80`/`sm_86`).
    #[must_use]
    pub const fn supports_fp8(self) -> bool {
        self.cc_major > 8 || (self.cc_major == 8 && self.cc_minor >= 9)
    }

    /// True when the GPU supports `sm_120a`-style `mma.sync.kind::mxf4nvf4.block_scale`
    /// (`sm_120a`/`sm_121a` ONLY — rejected by `ptxas` on `sm_100a`, `sm_90a`, `sm_89`, `sm_80`).
    #[must_use]
    pub const fn supports_block_scaled_mma_sync(self) -> bool {
        self.cc_major == 12
    }

    /// True when the GPU supports Datacenter Blackwell `tcgen05` + Tensor Memory (`TMEM`)
    /// (`sm_100a`/`sm_103a` ONLY).
    #[must_use]
    pub const fn supports_tmem_tcgen05(self) -> bool {
        self.cc_major == 10
    }

    /// True when the GPU supports Hopper `wgmma` asynchronous warpgroup MMA (`sm_90a` ONLY).
    #[must_use]
    pub const fn supports_wgmma(self) -> bool {
        self.cc_major == 9
    }

    /// True when running without `sm_120a` block-scaled `mma.sync` kernels (`sm_80`, `sm_86`,
    /// `sm_89`, `sm_90a`, `sm_100a`/`sm_103a`).
    #[must_use]
    pub const fn is_sm89_mode(self) -> bool {
        self.sm89_mode
    }

    /// Canonical CUDA architecture flag (`"sm_120a"`, `"sm_121a"`, `"sm_100a"`, `"sm_90a"`,
    /// `"sm_89"`, `"sm_86"`, `"sm_80"`, etc.).
    #[must_use]
    pub fn arch_name(self) -> String {
        if cfg!(feature = "aot-embed") {
            return KERNEL_ARCH.to_owned();
        }
        if let Ok(ov) = env::var("SIPHON_CUDA_ARCH")
            && !ov.trim().is_empty()
        {
            return ov.trim().to_owned();
        }
        cc_pair_to_arch(self.cc_major, self.cc_minor)
    }

    /// Converts these runtime capabilities into the matching [`siphon_kernels::EngineTarget`].
    #[must_use]
    pub fn to_engine_target(self) -> siphon_kernels::EngineTarget {
        siphon_kernels::EngineTarget::cuda(self.arch_name(), self.cluster16, self.fast_math)
    }

    /// Returns compile-time default capabilities (used under `--features aot-embed` or when no
    /// live CUDA device has been opened yet).
    #[must_use]
    pub fn from_compile_defaults() -> Self {
        let (cc_major, cc_minor) = parse_cc_from_arch(KERNEL_ARCH);
        let sm89_mode = cfg!(sm89);
        Self {
            cc_major,
            cc_minor,
            sm89_mode,
            block_scaled_mma: !sm89_mode,
            cluster16: cfg!(cluster16),
            cublas_fallback: cfg!(cublas_fallback),
            fast_math: cfg!(fast_math) || env::var("SIPHON_FAST_MATH").as_deref() == Ok("1"),
        }
    }

    /// Detects capabilities from a live [`CudaContext`].
    fn detect_from_context(ctx: &CudaContext, ordinal: usize) -> anyhow::Result<Self> {
        let (major, minor) = ctx.compute_capability()?;
        let device = format!("sm_{major}{minor}");
        let name = ctx.name()?;
        if cfg!(feature = "aot-embed") {
            let runs = if cfg!(cublas_fallback) {
                "portable cuBLASLt fallback GPUs"
            } else if matches!(KERNEL_ARCH, "sm_100a" | "sm_103a") {
                "B200 / GB200 / B300 (Blackwell datacenter, sm_100a) GPUs"
            } else if KERNEL_ARCH == "sm_90a" {
                "H100 / H200 (Hopper, sm_90a) GPUs"
            } else if KERNEL_ARCH == "sm_86" {
                "RTX 30-series (Ampere, sm_86) GPUs"
            } else if KERNEL_ARCH == "sm_80" {
                "A100 (Ampere, sm_80) GPUs"
            } else if cfg!(sm89) {
                "RTX 40-series / L40S (Ada, sm_89) GPUs"
            } else {
                "RTX 50-series, RTX PRO Blackwell, and DGX Spark (sm_120/sm_121) GPUs"
            };
            ensure!(
                KERNEL_ARCH.trim_end_matches('a') == device,
                "this --features aot-embed binary embeds kernels for {KERNEL_ARCH} ({runs}), \
                 but CUDA device {ordinal} ({name}) is {device}"
            );
            return Ok(Self {
                cc_major: major,
                cc_minor: minor,
                sm89_mode: cfg!(sm89),
                block_scaled_mma: !cfg!(sm89),
                cluster16: cfg!(cluster16),
                cublas_fallback: cfg!(cublas_fallback),
                fast_math: cfg!(fast_math),
            });
        }

        let arch = env::var("SIPHON_CUDA_ARCH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cc_pair_to_arch(major, minor));
        let cluster16_override = match env::var("SIPHON_CLUSTER16").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        };
        let fast_math = cfg!(fast_math) || env::var("SIPHON_FAST_MATH").as_deref() == Ok("1");
        let mut caps = Self::from_arch_and_name(&arch, &name, cluster16_override, fast_math);
        caps.cc_major = major;
        caps.cc_minor = minor;
        Ok(caps)
    }
}

fn cc_pair_to_arch(major: i32, minor: i32) -> String {
    match (major, minor) {
        (12, 0) => "sm_120a".to_owned(),
        (12, 1) => "sm_121a".to_owned(),
        (10, 0 | 3) => "sm_100a".to_owned(),
        (9, 0) => "sm_90a".to_owned(),
        (maj, min) if maj > 0 => format!("sm_{maj}{min}"),
        _ => KERNEL_ARCH.to_owned(),
    }
}

fn cc_to_arch(cc: &str) -> String {
    match cc.trim() {
        "8.0" => "sm_80".to_owned(),
        "8.6" => "sm_86".to_owned(),
        "8.9" => "sm_89".to_owned(),
        "9.0" => "sm_90a".to_owned(),
        "10.0" | "10.3" => "sm_100a".to_owned(),
        "12.0" => "sm_120a".to_owned(),
        "12.1" => "sm_121a".to_owned(),
        other if other.starts_with("sm_") => other.to_owned(),
        other => format!("sm_{}", other.replace('.', "")),
    }
}

fn parse_cc_from_arch(arch: &str) -> (i32, i32) {
    let digits = arch
        .trim_start_matches("sm_")
        .trim_end_matches('a')
        .trim_end_matches('f');
    if digits.len() >= 2
        && let Ok(maj) = digits[..digits.len() - 1].parse::<i32>()
        && let Ok(min) = digits[digits.len() - 1..].parse::<i32>()
    {
        return (maj, min);
    }
    (12, 0)
}

fn gpu_name_supports_cluster16(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.contains("5090")
        || upper.contains("RTX PRO 6000")
        || upper.contains("PRO 6000")
        || upper.contains("GB202")
}

static ACTIVE_ARCH_CAPS: RwLock<Option<GpuArchCaps>> = RwLock::new(None);

/// Returns the active GPU's runtime architecture capabilities.
///
/// Populated automatically by [`Gpu::new`]; before a CUDA context is opened (e.g. during
/// background JIT pre-warming), probes `nvidia-smi` via `siphon-kernels` in default JIT mode
/// or returns the build-time target under `--features aot-embed`.
#[must_use]
pub fn runtime_arch_caps() -> GpuArchCaps {
    if let Ok(guard) = ACTIVE_ARCH_CAPS.read()
        && let Some(caps) = *guard
    {
        return caps;
    }
    if cfg!(feature = "aot-embed") {
        return GpuArchCaps::from_compile_defaults();
    }
    if let Some((cc, name)) = siphon_kernels::detect_nvidia_gpu() {
        let arch = env::var("SIPHON_CUDA_ARCH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cc_to_arch(&cc));
        let cluster16_override = match env::var("SIPHON_CLUSTER16").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        };
        let fast_math = cfg!(fast_math) || env::var("SIPHON_FAST_MATH").as_deref() == Ok("1");
        return GpuArchCaps::from_arch_and_name(&arch, &name, cluster16_override, fast_math);
    }
    GpuArchCaps::from_compile_defaults()
}

/// Returns whether the active GPU supports Blackwell block-scaled MMA (`sm_120+`).
#[must_use]
pub fn runtime_block_scaled_mma() -> bool {
    runtime_arch_caps().block_scaled_mma
}

#[must_use]
pub(crate) fn is_sm89_mode() -> bool {
    runtime_arch_caps().sm89_mode
}

#[must_use]
pub(crate) fn supports_pdl() -> bool {
    runtime_arch_caps().supports_pdl()
}

#[must_use]
pub(crate) fn is_cluster16() -> bool {
    runtime_arch_caps().cluster16
}

#[must_use]
pub(crate) fn is_cublas_fallback() -> bool {
    runtime_arch_caps().cublas_fallback
}

#[cfg(target_os = "linux")]
fn read_linux_meminfo() -> Option<(usize, usize)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&text)
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_meminfo(text: &str) -> Option<(usize, usize)> {
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        }
        if total_kib.is_some() && avail_kib.is_some() {
            break;
        }
    }
    Some((
        total_kib?.saturating_mul(1024),
        avail_kib?.saturating_mul(1024),
    ))
}

/// One CUDA device and the stream every op launches on.
///
/// All work runs on that one stream, so cudarc's per-buffer events, which order work
/// across streams, are turned off. They would also break CUDA graph capture: a captured
/// stream cannot wait on an event recorded outside the capture.
/// Use [`Self::stream`] for operations on model buffers, or synchronize access
/// explicitly before sharing those buffers with another stream.
#[derive(Debug)]
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    caps: GpuArchCaps,
    ordinal: usize,
    is_integrated: bool,
}

impl Gpu {
    /// Opens the CUDA device at the given zero-based ordinal and creates its inference stream.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA device or stream cannot be opened, or (under
    /// `--features aot-embed`) if the device's compute capability differs from the embedded cubins.
    pub fn new(ordinal: usize) -> anyhow::Result<Self> {
        // Guard against `cudarc::driver::CudaContext::new` panicking on non-NVIDIA Linux hosts
        // where `libcuda.so.1` is absent (e.g. AMD ROCm or Intel Vulkan-only machines).
        #[cfg(target_os = "linux")]
        // SAFETY: Probing whether the NVIDIA driver shared library is present before invoking cudarc.
        if unsafe { libloading::Library::new("libcuda.so.1") }
            .or_else(|_| unsafe { libloading::Library::new("libcuda.so") })
            .is_err()
        {
            anyhow::bail!("NVIDIA CUDA driver (libcuda.so.1) not available on this host");
        }
        let ctx =
            CudaContext::new(ordinal).with_context(|| format!("opening CUDA device {ordinal}"))?;
        let caps = GpuArchCaps::detect_from_context(&ctx, ordinal)?;
        let is_integrated = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .is_ok_and(|v| v != 0);
        if let Ok(mut guard) = ACTIVE_ARCH_CAPS.write() {
            *guard = Some(caps);
        }
        // SAFETY: nothing has been allocated in this context yet, and every buffer and launch
        // afterwards goes through the one stream below, which orders all work itself.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        Ok(Self {
            ctx,
            stream,
            caps,
            ordinal,
            is_integrated,
        })
    }

    /// Returns the number of available CUDA devices on this host.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot be initialized or queried.
    pub fn device_count() -> anyhow::Result<usize> {
        let count = CudaContext::device_count().context("querying CUDA device count")?;
        usize::try_from(count).context("negative CUDA device count")
    }

    /// Returns whether CUDA device `src_ordinal` can directly access memory on `dst_ordinal`
    /// over PCIe or NVLink peer-to-peer (P2P).
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver cannot be initialized, an ordinal is invalid, or
    /// `cuDeviceCanAccessPeer` fails.
    pub fn can_access_peer(src_ordinal: usize, dst_ordinal: usize) -> anyhow::Result<bool> {
        if src_ordinal == dst_ordinal {
            return Ok(false);
        }
        cudarc::driver::result::init().context("initializing CUDA driver for P2P query")?;
        let src_idx =
            std::ffi::c_int::try_from(src_ordinal).context("source CUDA ordinal out of range")?;
        let dst_idx =
            std::ffi::c_int::try_from(dst_ordinal).context("peer CUDA ordinal out of range")?;
        let src_dev = cudarc::driver::result::device::get(src_idx)
            .with_context(|| format!("resolving CUDA device {src_ordinal}"))?;
        let dst_dev = cudarc::driver::result::device::get(dst_idx)
            .with_context(|| format!("resolving CUDA device {dst_ordinal}"))?;
        let mut can_access: std::ffi::c_int = 0;
        // SAFETY: `src_dev` and `dst_dev` are valid handles from `cuDeviceGet`, and
        // `can_access` is a writable stack `c_int`.
        unsafe { sys::cuDeviceCanAccessPeer(&raw mut can_access, src_dev, dst_dev) }
            .result()
            .with_context(|| {
                format!("querying P2P capability from CUDA device {src_ordinal} to {dst_ordinal}")
            })?;
        Ok(can_access != 0)
    }

    /// Enables direct peer-to-peer (P2P) memory access from `self` to `peer` if supported.
    ///
    /// Returns `Ok(true)` if P2P access is enabled (including when already enabled), and
    /// `Ok(false)` when `self` and `peer` are the same device or P2P is unsupported.
    ///
    /// # Errors
    ///
    /// Returns an error if capability probing, binding `self`'s context, or
    /// `cuCtxEnablePeerAccess` fails with an unexpected CUDA error.
    pub fn enable_peer_access(&self, peer: &Self) -> anyhow::Result<bool> {
        if self.ordinal == peer.ordinal {
            return Ok(false);
        }
        if !Self::can_access_peer(self.ordinal, peer.ordinal)? {
            return Ok(false);
        }
        self.ctx.bind_to_thread().with_context(|| {
            format!(
                "binding CUDA device {} before enabling P2P to device {}",
                self.ordinal, peer.ordinal
            )
        })?;
        // SAFETY: `self.ctx` is bound to the calling thread, `peer.ctx.cu_ctx()` is a live
        // CUDA context on a peer-accessible device, and flags must be 0 per the CUDA Driver API.
        let status = unsafe { sys::cuCtxEnablePeerAccess(peer.ctx.cu_ctx(), 0) };
        match status {
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
                Ok(true)
            }
            other => {
                other.result().with_context(|| {
                    format!(
                        "enabling CUDA P2P access from device {} to device {}",
                        self.ordinal, peer.ordinal
                    )
                })?;
                Ok(true)
            }
        }
    }

    /// Zero-based CUDA device ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// True when this GPU shares unified system memory with the host CPU (e.g. DGX Spark GB10).
    #[must_use]
    pub const fn is_integrated(&self) -> bool {
        self.is_integrated
    }

    /// Runtime architecture capabilities detected for this device.
    #[must_use]
    pub const fn arch_caps(&self) -> GpuArchCaps {
        self.caps
    }

    /// Reads the number of streaming multiprocessors on this device.
    ///
    /// # Errors
    ///
    /// Returns an error if the driver cannot read the device attribute.
    pub fn sms(&self) -> anyhow::Result<usize> {
        let sms = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        Ok(usize::try_from(sms)?)
    }

    /// Reads the device's L2 cache size in bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the driver cannot read the device attribute.
    pub fn l2_cache_bytes(&self) -> anyhow::Result<usize> {
        let bytes = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?;
        Ok(usize::try_from(bytes.max(0))?)
    }

    /// Computes theoretical peak DRAM bandwidth in bytes/second from memory clock rate and
    /// bus width (`2 * mem_clock_khz * 1e3 * bus_width_bits / 8`), falling back to the
    /// architecture baseline when a driver reports zero.
    ///
    /// # Errors
    ///
    /// Returns an error if the driver cannot read the device attributes.
    pub fn dram_bandwidth_bytes_per_sec(&self) -> anyhow::Result<f64> {
        let clock_khz = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
        let bus_bits = self
            .ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
        if clock_khz > 0 && bus_bits > 0 {
            let hz = f64::from(clock_khz) * 1e3;
            let bytes_per_transfer = f64::from(bus_bits) / 8.0;
            Ok(2.0 * hz * bytes_per_transfer)
        } else if (self.caps.cc_major, self.caps.cc_minor) == (12, 1) || self.is_integrated {
            // DGX Spark GB10 unified LPDDR5X (~273 GB/s).
            Ok(273e9)
        } else if self.caps.cc_major == 10 {
            // B200 / GB200 HBM3e (~8.0 TB/s).
            Ok(8.0e12)
        } else if self.caps.cc_major == 9 {
            // H100 SXM HBM3 baseline (~3.35 TB/s).
            Ok(3.35e12)
        } else if (self.caps.cc_major, self.caps.cc_minor) == (8, 0) {
            // A100 80GB HBM2e (~2.0 TB/s).
            Ok(2.0e12)
        } else {
            Ok(if self.caps.sm89_mode {
                1.008e12
            } else {
                1.792e12
            })
        }
    }

    /// The driver context used for allocations and kernel loading on this device.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// The stream that orders this device's inference work and buffer accesses.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Returns unused cached blocks in the device's default memory pool to the CUDA driver
    /// so subsequent VMM (`PagePool`) or other allocations see every freed byte.
    ///
    /// # Errors
    ///
    /// Returns an error if the context cannot be bound or the driver rejects the trim.
    pub fn trim_mem_pool(&self) -> anyhow::Result<()> {
        use sys::CUmemPool_attribute as A;

        self.ctx.bind_to_thread()?;
        // SAFETY: the device comes from a live context.
        let pool = unsafe { cudarc::driver::result::device::get_mem_pool(self.ctx.cu_device()) }?;
        // SAFETY: `pool` is the device's default memory pool; trimming to 0 releases only
        // memory not currently in use.
        unsafe { sys::cuMemPoolTrimTo(pool, 0) }
            .result()
            .context("trimming the CUDA memory pool")?;
        // Reset pool high-water marks after trimming (e.g. after streaming weight quantization
        // finishes before `PagePool::new`) so transient pre-pool peaks are not double-counted
        // alongside the later KV pool allocation.
        for attr in [
            A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            A::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
        ] {
            let mut zero = 0u64;
            // SAFETY: setting either *_HIGH attribute to 0 resets it to the current level.
            unsafe {
                sys::cuMemPoolSetAttribute(pool, attr, ptr::from_mut(&mut zero).cast::<c_void>())
            }
            .result()
            .context("resetting CUDA memory pool high-water mark")?;
        }
        Ok(())
    }

    /// The device's free memory and what this process's buffers take from the memory pool
    /// that every allocation comes from (cudarc allocates with `cuMemAllocAsync`). The pool
    /// leaves out the CUDA context, the module images and the CUDA graphs.
    ///
    /// # Errors
    ///
    /// Returns an error if the driver cannot read memory or pool attributes.
    pub fn memory(&self) -> anyhow::Result<MemoryUse> {
        use sys::CUmemPool_attribute as A;

        self.ctx.bind_to_thread()?;
        let (driver_free, driver_total) = self.ctx.mem_get_info()?;
        let (free, total) = {
            #[cfg(target_os = "linux")]
            {
                if self.is_integrated
                    && let Some((sys_total, sys_avail)) = read_linux_meminfo()
                {
                    const SAFETY_MARGIN_BYTES: usize = 2 << 30;
                    let total = if driver_total > 0 {
                        driver_total
                    } else {
                        sys_total
                    };
                    let floor = sys_avail.saturating_sub(SAFETY_MARGIN_BYTES).min(total);
                    (driver_free.max(floor), total)
                } else {
                    (driver_free, driver_total)
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                (driver_free, driver_total)
            }
        };
        // SAFETY: the device comes from a live context, and each attribute below is a u64.
        let pool = unsafe { cudarc::driver::result::device::get_mem_pool(self.ctx.cu_device()) }?;
        let attribute = |attr| -> anyhow::Result<usize> {
            let mut value = 0u64;
            // SAFETY: `pool` is the device's pool and `value` is the u64 the attribute
            // writes.
            unsafe {
                sys::cuMemPoolGetAttribute(pool, attr, ptr::from_mut(&mut value).cast::<c_void>())
            }
            .result()
            .context("reading a memory pool attribute")?;
            Ok(usize::try_from(value)?)
        };
        Ok(MemoryUse {
            free,
            total,
            pool_used: attribute(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
            pool_used_peak: attribute(A::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
            pool_reserved: attribute(A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
            pool_reserved_peak: attribute(A::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
        })
    }
}

/// A read-only buffer in page-locked host memory that kernels read through its mapped
/// device address, over PCIe, without taking device memory. For tensors that kernels only
/// gather a few rows of, such as the embedding table. The address stays valid inside CUDA
/// graphs.
#[derive(Debug)]
pub struct HostMapped<T> {
    /// A device slice of the mapped address, which this owns but never frees: it is leaked
    /// in `drop`, before the host memory goes.
    device: ManuallyDrop<CudaSlice<T>>,
    host: PinnedHostSlice<T>,
    host_ptr: *mut T,
}

// SAFETY: `PinnedHostSlice<T>` owns the page-locked allocation and is `Send`; `host_ptr`
// points into that allocation for the lifetime of `HostMapped<T>`.
unsafe impl<T: Send> Send for HostMapped<T> {}
// SAFETY: shared references only expose read-only host pointers / device slices unless
// explicitly synchronized by the caller (e.g. via system-scope atomics in `CpuMoeRuntime`).
unsafe impl<T: Sync> Sync for HostMapped<T> {}

impl<T: DeviceRepr + ValidAsZeroBits + Copy> HostMapped<T> {
    /// Copies `values` into new page-locked, write-combined host memory mapped into the
    /// device's address space.
    ///
    /// # Errors
    ///
    /// Returns an error if the host allocation or the CUDA address mapping fails.
    pub fn new(stream: &Arc<CudaStream>, values: &[T]) -> anyhow::Result<Self> {
        Self::new_with_flags(
            stream,
            values,
            sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_WRITECOMBINED,
        )
    }

    /// Copies `values` into new page-locked, **CPU-cacheable** (write-back) host memory mapped
    /// into the device's address space. Use when both CPU AVX-512 kernels (which require L1/L2/L3
    /// caching) and GPU UVA kernels read the buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the host allocation or the CUDA address mapping fails.
    pub fn new_cacheable(stream: &Arc<CudaStream>, values: &[T]) -> anyhow::Result<Self> {
        Self::new_with_flags(stream, values, sys::CU_MEMHOSTALLOC_DEVICEMAP)
    }

    fn new_with_flags(stream: &Arc<CudaStream>, values: &[T], flags: u32) -> anyhow::Result<Self> {
        let ctx = stream.context();
        // SAFETY: every element is written below before any kernel reads it.
        let mut host = unsafe { ctx.alloc_pinned_with_flags::<T>(values.len().max(1), flags) }
            .context("allocating mapped host memory")?;
        if !values.is_empty() {
            host.as_mut_slice()?[..values.len()].copy_from_slice(values);
        }
        let host_ptr = host.as_mut_ptr()?;
        let mut address: sys::CUdeviceptr = 0;
        // SAFETY: `host` was allocated with CU_MEMHOSTALLOC_DEVICEMAP in this context, which
        // is bound to the thread, and `address` is where the call writes its device address.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&raw mut address, host_ptr.cast::<c_void>(), 0)
        }
        .result()
        .context("mapping host memory")?;
        // SAFETY: `address` maps the `values.len()` elements of `host`, which outlives the
        // slice: `drop` leaks the slice, so cudarc never frees the address as device memory.
        let device = unsafe { stream.upgrade_device_ptr::<T>(address, values.len()) };
        Ok(Self {
            device: ManuallyDrop::new(device),
            host,
            host_ptr,
        })
    }

    /// Allocates `len` elements of page-locked, write-combined host memory mapped into the
    /// device's address space, letting `init` populate the buffer directly without a second
    /// host copy.
    ///
    /// # Errors
    ///
    /// Returns an error if allocation, initialization, or CUDA address mapping fails.
    pub fn from_writer(
        stream: &Arc<CudaStream>,
        len: usize,
        init: impl FnOnce(&mut [T]) -> anyhow::Result<()>,
    ) -> anyhow::Result<Self> {
        let ctx = stream.context();
        // SAFETY: `init` populates the buffer before any kernel reads it.
        let mut host = unsafe {
            ctx.alloc_pinned_with_flags::<T>(
                len.max(1),
                sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            )
        }
        .context("allocating mapped host memory")?;
        if len > 0 {
            init(&mut host.as_mut_slice()?[..len])?;
        }
        let host_ptr = host.as_mut_ptr()?;
        let mut address: sys::CUdeviceptr = 0;
        // SAFETY: `host` was allocated with CU_MEMHOSTALLOC_DEVICEMAP in this context.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&raw mut address, host_ptr.cast::<c_void>(), 0)
        }
        .result()
        .context("mapping host memory")?;
        // SAFETY: `address` maps the `len` elements of `host`, which outlives the slice.
        let device = unsafe { stream.upgrade_device_ptr::<T>(address, len) };
        Ok(Self {
            device: ManuallyDrop::new(device),
            host,
            host_ptr,
        })
    }

    /// Allocates `len` uninitialized elements of page-locked host memory mapped into the
    /// device's address space for GPU DMA capture/restore (such as Qwen 4 prefix slabs).
    ///
    /// # Safety
    ///
    /// Callers must initialize every element (for example via `cuMemcpyAsync` on `stream`)
    /// before reading from host or device.
    ///
    /// # Errors
    ///
    /// Returns an error if allocation or CUDA address mapping fails.
    pub(crate) unsafe fn alloc_uninit(
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> anyhow::Result<Self> {
        let ctx = stream.context();
        // SAFETY: caller guarantees initialization before any read.
        let mut host =
            unsafe { ctx.alloc_pinned_with_flags::<T>(len.max(1), sys::CU_MEMHOSTALLOC_DEVICEMAP) }
                .context("allocating uninitialized mapped host memory")?;
        let host_ptr = host.as_mut_ptr()?;
        let mut address: sys::CUdeviceptr = 0;
        // SAFETY: `host` was allocated with CU_MEMHOSTALLOC_DEVICEMAP in this context.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&raw mut address, host_ptr.cast::<c_void>(), 0)
        }
        .result()
        .context("mapping host memory")?;
        // SAFETY: `address` maps the `len` elements of `host`, which outlives the slice.
        let device = unsafe { stream.upgrade_device_ptr::<T>(address, len) };
        Ok(Self {
            device: ManuallyDrop::new(device),
            host,
            host_ptr,
        })
    }

    /// Allocates `len` zero-initialized elements of page-locked host memory mapped into the
    /// device's address space for GPU read/write access (such as offloaded QSA KV caches).
    ///
    /// # Errors
    ///
    /// Returns an error if allocation or CUDA address mapping fails.
    pub fn alloc_zeros(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self> {
        let ctx = stream.context();
        // SAFETY: zeroed via `write_bytes` below before any kernel reads it.
        let mut host =
            unsafe { ctx.alloc_pinned_with_flags::<T>(len.max(1), sys::CU_MEMHOSTALLOC_DEVICEMAP) }
                .context("allocating zeroed mapped host memory")?;
        let host_ptr = host.as_mut_ptr()?;
        if len > 0 {
            // SAFETY: `T: ValidAsZeroBits` and `host` owns at least `len` elements of `T`.
            unsafe {
                ptr::write_bytes(host_ptr, 0, len);
            }
        }
        let mut address: sys::CUdeviceptr = 0;
        // SAFETY: `host` was allocated with CU_MEMHOSTALLOC_DEVICEMAP in this context.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&raw mut address, host_ptr.cast::<c_void>(), 0)
        }
        .result()
        .context("mapping host memory")?;
        // SAFETY: `address` maps the `len` elements of `host`, which outlives the slice.
        let device = unsafe { stream.upgrade_device_ptr::<T>(address, len) };
        Ok(Self {
            device: ManuallyDrop::new(device),
            host,
            host_ptr,
        })
    }

    /// Copies a device buffer into new page-locked, write-combined host memory mapped into
    /// the device's address space, synchronizing `stream` so the copy completes before return.
    ///
    /// # Errors
    ///
    /// Returns an error if the host allocation, D2H copy, synchronization, or CUDA address
    /// mapping fails.
    pub fn from_device(stream: &Arc<CudaStream>, src: &impl DeviceIn<T>) -> anyhow::Result<Self> {
        let src = src.view();
        let ctx = stream.context();
        let len = src.len();
        // SAFETY: `cuMemcpyDtoHAsync_v2` + `stream.synchronize()` initializes every element
        // before any kernel reads it.
        let mut host = unsafe {
            ctx.alloc_pinned_with_flags::<T>(
                len.max(1),
                sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_WRITECOMBINED,
            )
        }
        .context("allocating mapped host memory")?;
        let host_ptr = host.as_mut_ptr()?;
        if len > 0 {
            ctx.bind_to_thread()?;
            let (dptr, _guard) = src.device_ptr(stream);
            let bytes = len * size_of::<T>();
            // SAFETY: `host` holds `len` elements of `T` and `dptr` holds `len` elements.
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    host_ptr.cast::<c_void>(),
                    dptr,
                    bytes,
                    stream.cu_stream(),
                )
            }
            .result()
            .context("copying device tensor into mapped host memory")?;
            stream.synchronize()?;
        }
        let mut address: sys::CUdeviceptr = 0;
        // SAFETY: `host` was allocated with CU_MEMHOSTALLOC_DEVICEMAP in this context, which
        // is bound to the thread, and `address` is where the call writes its device address.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&raw mut address, host_ptr.cast::<c_void>(), 0)
        }
        .result()
        .context("mapping host memory")?;
        // SAFETY: `address` maps the `len` elements of `host`, which outlives the slice.
        let device = unsafe { stream.upgrade_device_ptr::<T>(address, len) };
        Ok(Self {
            device: ManuallyDrop::new(device),
            host,
            host_ptr,
        })
    }
}

/// Asynchronously copies `src.len()` elements of `T` from any unified-virtual-address buffer
/// `src` (device memory or [`HostMapped`]) into `dst` on `stream`.
pub(crate) fn copy_uva_async<T: DeviceRepr>(
    stream: &CudaStream,
    src: &impl DeviceIn<T>,
    dst: &mut impl DeviceOut<T>,
) -> anyhow::Result<()> {
    let src = src.view();
    let mut dst = dst.view_mut();
    ensure!(
        src.len() == dst.len(),
        "UVA copy length mismatch: src has {} elements, dst has {} elements",
        src.len(),
        dst.len()
    );
    if src.is_empty() {
        return Ok(());
    }
    stream.context().bind_to_thread()?;
    let (src_ptr, _src_guard) = src.device_ptr(stream);
    let (dst_ptr, _dst_guard) = dst.device_ptr_mut(stream);
    let bytes = src.len() * size_of::<T>();
    // SAFETY: `src_ptr` and `dst_ptr` are valid UVA addresses for `bytes` on `stream`'s
    // bound context.
    unsafe { sys::cuMemcpyAsync(dst_ptr, src_ptr, bytes, stream.cu_stream()) }
        .result()
        .context("async UVA copy")?;
    Ok(())
}

/// Asynchronously copies `bytes` between raw unified-virtual-address pointers on `stream`.
///
/// # Safety
///
/// Both `src_ptr..src_ptr + bytes` and `dst_ptr..dst_ptr + bytes` must be valid, non-overlapping
/// UVA ranges (device VRAM or `HostMapped` pinned RAM) live until `stream` completes the copy.
pub(crate) unsafe fn copy_uva_bytes_async(
    stream: &CudaStream,
    src_ptr: u64,
    dst_ptr: u64,
    bytes: usize,
) -> anyhow::Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller guarantees valid UVA ranges on `stream`'s bound context.
    unsafe { sys::cuMemcpyAsync(dst_ptr, src_ptr, bytes, stream.cu_stream()) }
        .result()
        .context("async raw UVA copy")?;
    Ok(())
}

impl<T> HostMapped<T> {
    /// The buffer as a device slice, for kernels to read. Kernels must not write it.
    #[must_use]
    pub fn slice(&self) -> &CudaSlice<T> {
        &self.device
    }

    /// Mutable view of the mapped host buffer as a device slice, for in-place UVA updates
    /// (such as offloaded QSA KV caches or swapping cold/hot MoE experts during offload).
    #[must_use]
    pub fn slice_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.device
    }

    /// Mutable view of the underlying page-locked host buffer for CPU-side staging writes.
    ///
    /// Callers must ensure no queued GPU kernel is reading the buffer concurrently.
    ///
    /// # Errors
    ///
    /// Returns an error if `cudarc` fails to expose the pinned slice mutably.
    pub fn as_host_mut_slice(&mut self) -> anyhow::Result<&mut [T]>
    where
        T: DeviceRepr + ValidAsZeroBits,
    {
        self.host
            .as_mut_slice()
            .context("borrowing mapped host memory mutably")
    }

    /// Raw read-only host pointer to the pinned memory backing this buffer.
    #[must_use]
    pub const fn host_ptr(&self) -> *const T {
        self.host_ptr.cast_const()
    }

    /// Raw mutable host pointer to the pinned memory backing this buffer.
    #[must_use]
    pub const fn host_mut_ptr(&mut self) -> *mut T {
        self.host_ptr
    }

    /// Bytes of host memory the buffer takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.host.num_bytes()
    }
}

impl<T> Drop for HostMapped<T> {
    fn drop(&mut self) {
        // SAFETY: `device` is not used again. Leaking it keeps cudarc from freeing a host
        // address as device memory; `host` frees the memory after this.
        let device = unsafe { ManuallyDrop::take(&mut self.device) };
        let stream = Arc::clone(device.stream());
        let _ = device.leak();
        // Kernels that read the buffer may still be queued.
        let _ = stream.synchronize();
    }
}

/// Ephemeral stream-ordered CUDA memory pool for short-lived load-time buffers (such as
/// BF16 source weights, raw MXFP8 experts, or uncompressed 8-bit NVFP4 scales that are
/// repacked into permanent tensors and dropped during model or draft loading).
///
/// Keeping short-lived buffers out of the device's default memory pool stops them from
/// sharing 32 MiB slabs with permanent tensors. Permanent tensors then pack densely in the
/// default pool, and dropping this pool destroys it via `cuMemPoolDestroy` after draining
/// the stream, returning all of its backing slabs to the driver.
pub(crate) struct ScratchPool {
    pool: sys::CUmemoryPool,
    stream: Arc<CudaStream>,
}

impl ScratchPool {
    pub(crate) fn new(stream: &Arc<CudaStream>) -> anyhow::Result<Self> {
        stream.context().bind_to_thread()?;
        // SAFETY: `CUmemPoolProps` is plain old data; zeroing initializes `reserved` and
        // any CUDA-version-specific fields as required by `cuMemPoolCreate`.
        let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        props.location = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: stream.context().cu_device(),
        };
        let mut pool: sys::CUmemoryPool = ptr::null_mut();
        // SAFETY: `props` describes the bound context's device and `pool` receives the handle.
        unsafe { sys::cuMemPoolCreate(&raw mut pool, &raw const props) }
            .result()
            .context("creating temporary CUDA scratch memory pool")?;
        // Keep freed slabs cached inside this pool for immediate reuse across layers until
        // the entire pool is destroyed on drop.
        let mut threshold = u64::MAX;
        // SAFETY: `pool` is a live memory pool and `threshold` is a `u64`.
        let res = unsafe {
            sys::cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                ptr::from_mut(&mut threshold).cast::<c_void>(),
            )
        };
        if let Err(err) = res.result() {
            // SAFETY: `pool` has no live allocations; destroy it before returning the error.
            unsafe {
                let _ = sys::cuMemPoolDestroy(pool);
            }
            return Err(err).context("configuring temporary CUDA scratch memory pool");
        }
        Ok(Self {
            pool,
            stream: Arc::clone(stream),
        })
    }

    /// Allocates an uninitialized buffer of `len` elements of `T` from this scratch pool.
    ///
    /// # Safety
    ///
    /// Caller must initialize all elements before any kernel reads them.
    unsafe fn alloc_uninit<T: DeviceRepr>(
        &self,
        len: usize,
    ) -> anyhow::Result<ScratchSlice<'_, T>> {
        self.stream.context().bind_to_thread()?;
        let bytes = len
            .checked_mul(size_of::<T>())
            .context("scratch buffer size overflow")?;
        let mut dptr: sys::CUdeviceptr = 0;
        // SAFETY: `self.pool` and `self.stream` belong to the bound context; allocating at
        // least 1 byte guarantees a valid non-null pointer for `upgrade_device_ptr`.
        unsafe {
            sys::cuMemAllocFromPoolAsync(
                &raw mut dptr,
                bytes.max(1),
                self.pool,
                self.stream.cu_stream(),
            )
        }
        .result()
        .context("allocating from temporary CUDA scratch pool")?;
        // SAFETY: `dptr` was allocated from `self.pool` on `self.stream` for at least `bytes`,
        // and `ScratchSlice::drop` leaks the `CudaSlice` and calls `cuMemFreeAsync` before
        // `self` can drop.
        let slice = unsafe { self.stream.upgrade_device_ptr::<T>(dptr, len) };
        Ok(ScratchSlice {
            slice: ManuallyDrop::new(slice),
            pool: self,
        })
    }

    /// Allocates a zero-initialized buffer of `len` elements of `T` from this scratch pool.
    pub(crate) fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> anyhow::Result<ScratchSlice<'_, T>> {
        // SAFETY: zero-filled immediately below before returning; `ValidAsZeroBits` holds.
        let mut buf = unsafe { self.alloc_uninit::<T>(len)? };
        if len > 0 {
            self.stream.memset_zeros(&mut *buf)?;
        }
        Ok(buf)
    }

    /// Uploads `values` into a temporary buffer backed by this scratch pool.
    pub(crate) fn clone_htod<T: DeviceRepr>(
        &self,
        values: &[T],
    ) -> anyhow::Result<ScratchSlice<'_, T>> {
        // SAFETY: every element is overwritten by `memcpy_htod` immediately below.
        let mut buf = unsafe { self.alloc_uninit::<T>(values.len())? };
        if !values.is_empty() {
            self.stream.memcpy_htod(values, &mut *buf)?;
        }
        Ok(buf)
    }
}

impl Drop for ScratchPool {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        // Drain every queued `cuMemFreeAsync` on this pool so destroying it returns all
        // backing slabs to the driver immediately.
        let _ = self.stream.synchronize();
        // SAFETY: Rust lifetimes guarantee every `ScratchSlice<'_, T>` has already dropped,
        // and synchronizing `self.stream` completed all queued frees.
        unsafe {
            let _ = sys::cuMemPoolDestroy(self.pool);
        }
    }
}

/// Owned temporary device buffer allocated from a [`ScratchPool`]. Derefs to [`CudaSlice<T>`].
pub(crate) struct ScratchSlice<'a, T> {
    slice: ManuallyDrop<CudaSlice<T>>,
    pool: &'a ScratchPool,
}

impl<T> Deref for ScratchSlice<'_, T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        &self.slice
    }
}

impl<T> DerefMut for ScratchSlice<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slice
    }
}

impl<T> Drop for ScratchSlice<'_, T> {
    fn drop(&mut self) {
        // SAFETY: `slice` is not used again; leaking stops cudarc from double-freeing it,
        // and we free the raw pointer stream-ordered back to `self.pool`.
        let slice = unsafe { ManuallyDrop::take(&mut self.slice) };
        let dptr = slice.leak();
        let _ = self.pool.stream.context().bind_to_thread();
        // SAFETY: `dptr` was allocated from `self.pool` on `self.pool.stream`.
        unsafe {
            let _ = sys::cuMemFreeAsync(dptr, self.pool.stream.cu_stream());
        }
    }
}

/// Alignment in bytes for sub-allocations inside [`DeviceArena`] (satisfies CUDA `uint4`,
/// tensor-core, and L2 cache-line alignment).
pub(crate) const ARENA_ALIGN: usize = 256;

/// Bump layout cursor for planning 256-byte-aligned offsets inside a [`DeviceArena`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ArenaCursor {
    offset: usize,
}

impl ArenaCursor {
    #[must_use]
    pub(crate) const fn at(offset: usize) -> Self {
        Self { offset }
    }

    /// Reserves space for `len` elements of `T` (at least 1 element so views are non-null)
    /// and returns its byte offset from the start of the arena.
    pub(crate) fn alloc<T>(&mut self, len: usize) -> usize {
        let start = self.offset.next_multiple_of(ARENA_ALIGN);
        let bytes = len.max(1) * size_of::<T>();
        self.offset = start + bytes;
        start
    }

    #[must_use]
    pub(crate) const fn end(self) -> usize {
        self.offset
    }
}

/// A single persistent GPU byte allocation carved into non-overlapping-in-time typed views.
///
/// The backing allocation never moves, so every [`ArenaSlice`] keeps a fixed `CUdeviceptr`
/// suitable for CUDA graph capture. Store `DeviceArena` AFTER all [`ArenaSlice`]s derived
/// from it so Rust's declaration-order drop leaks the views before freeing the backing slice.
#[derive(Debug)]
pub(crate) struct DeviceArena {
    backing: CudaSlice<u8>,
    base: u64,
}

impl DeviceArena {
    pub(crate) fn new(stream: &Arc<CudaStream>, bytes: usize) -> anyhow::Result<Self> {
        let backing = stream.alloc_zeros::<u8>(bytes.max(ARENA_ALIGN))?;
        let base = {
            let (base, _guard) = backing.device_ptr(stream);
            base
        };
        Ok(Self { backing, base })
    }

    /// Creates a typed non-owning view of `len` elements of `T` at `byte_offset`.
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset` is misaligned or the slice exceeds the backing allocation.
    pub(crate) fn slice<T>(
        &self,
        stream: &Arc<CudaStream>,
        byte_offset: usize,
        len: usize,
    ) -> ArenaSlice<T> {
        let align = align_of::<T>().max(16);
        assert!(
            byte_offset.is_multiple_of(align),
            "arena offset {byte_offset} not aligned to {align}"
        );
        let bytes = len * size_of::<T>();
        assert!(
            byte_offset.saturating_add(bytes) <= self.backing.len(),
            "arena slice [{byte_offset}..{}) exceeds backing len {}",
            byte_offset.saturating_add(bytes),
            self.backing.len()
        );
        // SAFETY: `self.backing` is a valid device allocation owned by this `DeviceArena`
        // (and dropped after all derived `ArenaSlice`s). `ArenaSlice::drop` leaks the
        // `CudaSlice` so cudarc never frees an interior pointer.
        let slice = unsafe { stream.upgrade_device_ptr::<T>(self.base + byte_offset as u64, len) };
        ArenaSlice {
            slice: ManuallyDrop::new(slice),
        }
    }
}

/// Non-owning typed view into a [`DeviceArena`]. Derefs to [`CudaSlice<T>`] so existing
/// kernel launchers and split borrows work unchanged.
#[derive(Debug)]
pub(crate) struct ArenaSlice<T> {
    slice: ManuallyDrop<CudaSlice<T>>,
}

impl<T> Deref for ArenaSlice<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        &self.slice
    }
}

impl<T> DerefMut for ArenaSlice<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slice
    }
}

impl<T> Drop for ArenaSlice<T> {
    fn drop(&mut self) {
        // SAFETY: `slice` points inside a `DeviceArena` backing buffer and is never used
        // again. Leaking it prevents cudarc from calling `cuMemFreeAsync` on an interior ptr.
        let slice = unsafe { ManuallyDrop::take(&mut self.slice) };
        let _ = slice.leak();
    }
}

/// Either an owned [`CudaSlice<T>`] or a view inside a [`DeviceArena`].
#[derive(Debug)]
pub(crate) enum ArenaBuf<T> {
    Owned(CudaSlice<T>),
    Arena(ArenaSlice<T>),
}

impl<T> Deref for ArenaBuf<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(s) => s,
            Self::Arena(s) => s,
        }
    }
}

impl<T> DerefMut for ArenaBuf<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Owned(s) => s,
            Self::Arena(s) => s,
        }
    }
}

/// Reusable page-locked host buffer for true async H2D/D2H DMA without pageable staging
/// stalls. Uses cacheable pinned memory (`flags = 0`) so both host writes (H2D) and host
/// reads (D2H) are fast.
///
/// Because [`Gpu`] turns off cudarc's per-buffer event tracking, callers explicitly order
/// host accesses against GPU streams using CUDA events before reusing or reading a buffer,
/// and synchronize any stream referencing the buffer before dropping it.
#[derive(Debug)]
pub(crate) struct PinnedBuf<T> {
    host: PinnedHostSlice<T>,
    ptr: *mut T,
    len: usize,
}

// SAFETY: `PinnedHostSlice<T>` owns the page-locked allocation and is `Send`; `ptr` points
// into that allocation and is only accessed through `&self` / `&mut self`.
unsafe impl<T: Send> Send for PinnedBuf<T> {}
// SAFETY: shared references only expose `&[T]` (read-only access to the pinned memory).
unsafe impl<T: Sync> Sync for PinnedBuf<T> {}

impl<T: DeviceRepr + ValidAsZeroBits + Copy> PinnedBuf<T> {
    /// Allocates a zero-initialized cacheable page-locked host buffer of `len` elements.
    pub fn zeros(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self> {
        let alloc_len = len.max(1);
        // SAFETY: zero bits are valid for `T` (`ValidAsZeroBits`) and written immediately below.
        let mut host = unsafe { stream.context().alloc_pinned_with_flags::<T>(alloc_len, 0) }
            .context("allocating pinned host buffer")?;
        let ptr = host.as_mut_ptr()?;
        // SAFETY: `ptr` points to `alloc_len` writable elements of `T`.
        unsafe { ptr::write_bytes(ptr, 0, alloc_len) };
        Ok(Self { host, ptr, len })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized elements for `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized elements and exclusively
            // borrowed by `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    /// Asynchronously copies `self[..count]` to the first `count` elements of `dst` on `stream`.
    pub fn copy_to_device(
        &self,
        stream: &CudaStream,
        count: usize,
        dst: &mut impl DeviceOut<T>,
    ) -> anyhow::Result<()> {
        self.copy_range_to_device(stream, 0..count, dst)
    }

    /// Asynchronously copies `self[range]` to the start of `dst` on `stream`.
    pub fn copy_range_to_device(
        &self,
        stream: &CudaStream,
        range: std::ops::Range<usize>,
        dst: &mut impl DeviceOut<T>,
    ) -> anyhow::Result<()> {
        let count = range.len();
        if count == 0 {
            return Ok(());
        }
        ensure!(
            range.end <= self.len,
            "pinned H2D range {:?} exceeds buffer length {}",
            range,
            self.len
        );
        let mut dst = dst.view_mut();
        ensure!(
            dst.len() >= count,
            "device destination has {} elements, expected at least {count}",
            dst.len()
        );
        stream.context().bind_to_thread()?;
        let (dptr, _guard) = dst.device_ptr_mut(stream);
        let bytes = count * std::mem::size_of::<T>();
        // SAFETY: `self.ptr.add(range.start)` lies within the live pinned allocation for
        // `count` elements, and `dptr` holds at least `count` elements.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dptr,
                self.ptr.add(range.start).cast::<c_void>(),
                bytes,
                stream.cu_stream(),
            )
        }
        .result()
        .context("async pinned H2D copy")?;
        let _ = &self.host;
        Ok(())
    }

    /// Asynchronously copies all elements of `src` into `self[..src.len()]` on `stream`.
    pub fn copy_from_device(
        &mut self,
        stream: &CudaStream,
        src: &impl DeviceIn<T>,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let count = src.len();
        if count == 0 {
            return Ok(());
        }
        ensure!(
            count <= self.len,
            "pinned D2H count {count} exceeds buffer length {}",
            self.len
        );
        stream.context().bind_to_thread()?;
        let (dptr, _guard) = src.device_ptr(stream);
        let bytes = count * std::mem::size_of::<T>();
        // SAFETY: `self.ptr` points to `count <= self.len` writable elements in the live
        // pinned allocation, and `dptr` holds `count` elements.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(self.ptr.cast::<c_void>(), dptr, bytes, stream.cu_stream())
        }
        .result()
        .context("async pinned D2H copy")?;
        let _ = &self.host;
        Ok(())
    }
}

/// Creates a lightweight synchronization event (timing disabled) on `stream`'s context.
pub(crate) fn sync_event(stream: &CudaStream) -> anyhow::Result<CudaEvent> {
    stream
        .context()
        .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
        .context("creating a synchronization event")
}

/// Verifies that the active CUDA device can launch a 16-block non-portable cluster for
/// `func` (requiring `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 1` already set).
///
/// Fails fast at module load with an actionable rebuild hint on non-GB202 Blackwell dies
/// (e.g. RTX 5080 / 5070 Ti / 5070 / 5060 Ti with 10–12 SMs/GPC) if a `SIPHON_CLUSTER16=1`
/// binary is run on them.
pub(crate) fn check_cluster16_support(
    ctx: &Arc<CudaContext>,
    func: &CudaFunction,
    name: &str,
    block_dim: u32,
    shared_mem_bytes: u32,
) -> anyhow::Result<()> {
    ctx.bind_to_thread()?;
    let config = sys::CUlaunchConfig {
        gridDimX: 16,
        gridDimY: 1,
        gridDimZ: 1,
        blockDimX: block_dim,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: shared_mem_bytes,
        hStream: ptr::null_mut(),
        attrs: ptr::null_mut(),
        numAttrs: 0,
    };
    let mut max_cluster: i32 = 0;
    // SAFETY: `func` is a loaded function on the bound context, `config` is valid, and
    // `max_cluster` receives the queried maximum potential cluster size.
    unsafe {
        sys::cuOccupancyMaxPotentialClusterSize(
            &raw mut max_cluster,
            func.cu_function(),
            &raw const config,
        )
    }
    .result()
    .with_context(|| format!("querying max cluster size for {name}"))?;
    ensure!(
        max_cluster >= 16,
        "this binary was compiled with SIPHON_CLUSTER16=1 (non-portable 16-block clusters \
         for GB202 GPUs like RTX 5090 / RTX PRO 6000), but {} supports at most {max_cluster} \
         blocks per cluster for {name}; rebuild with SIPHON_CLUSTER16=0",
        ctx.name()?
    );
    Ok(())
}

/// Device memory as [`Gpu::memory`] reads it, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct MemoryUse {
    /// Free on the device, for every process.
    pub free: usize,
    /// Total memory on the CUDA device.
    pub total: usize,
    /// Memory in live allocations from this process's default CUDA pool.
    pub pool_used: usize,
    /// High-water mark of memory used by live pool allocations.
    pub pool_used_peak: usize,
    /// Memory held by the pool from the driver, including allocation rounding.
    pub pool_reserved: usize,
    /// High-water mark of memory reserved by the pool.
    pub pool_reserved_peak: usize,
}

/// Device memory a launcher reads: a whole buffer or a view of rows of one.
pub trait DeviceIn<T> {
    /// Borrows the readable range without copying device memory.
    fn view(&self) -> CudaView<'_, T>;
}

impl<T> DeviceIn<T> for CudaSlice<T> {
    fn view(&self) -> CudaView<'_, T> {
        self.as_view()
    }
}

impl<T> DeviceIn<T> for CudaView<'_, T> {
    fn view(&self) -> CudaView<'_, T> {
        self.slice(..)
    }
}

impl<T> DeviceIn<T> for CudaViewMut<'_, T> {
    fn view(&self) -> CudaView<'_, T> {
        self.slice(..)
    }
}

impl<T> DeviceIn<T> for ScratchSlice<'_, T> {
    fn view(&self) -> CudaView<'_, T> {
        self.as_view()
    }
}

impl<T> DeviceIn<T> for ArenaSlice<T> {
    fn view(&self) -> CudaView<'_, T> {
        self.as_view()
    }
}

/// Device memory a launcher writes: a whole buffer or a view of rows of one.
pub trait DeviceOut<T> {
    /// Mutably borrows the writable range without copying device memory.
    fn view_mut(&mut self) -> CudaViewMut<'_, T>;
}

impl<T> DeviceOut<T> for CudaSlice<T> {
    fn view_mut(&mut self) -> CudaViewMut<'_, T> {
        self.as_view_mut()
    }
}

impl<T> DeviceOut<T> for CudaViewMut<'_, T> {
    fn view_mut(&mut self) -> CudaViewMut<'_, T> {
        self.slice_mut(..)
    }
}

impl<T> DeviceOut<T> for ScratchSlice<'_, T> {
    fn view_mut(&mut self) -> CudaViewMut<'_, T> {
        self.as_view_mut()
    }
}

impl<T> DeviceOut<T> for ArenaSlice<T> {
    fn view_mut(&mut self) -> CudaViewMut<'_, T> {
        self.as_view_mut()
    }
}

/// Bytes of the cubin that `build.rs` compiled when `--features aot-embed` is enabled, or `None`
/// in the default JIT-first build (which compiles & caches cubins on demand via `siphon-kernels`
/// or loads a separate `--kernels` / `SIPHON_JIT_DIR` bundle).
macro_rules! cubin {
    ($name:literal) => {{
        #[cfg(feature = "aot-embed")]
        {
            Some(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".cubin")).as_slice())
        }
        #[cfg(not(feature = "aot-embed"))]
        {
            let _ = $name;
            None::<&'static [u8]>
        }
    }};
}
pub(crate) use cubin;

/// Returns the [`siphon_kernels::EngineTarget`] matching the active GPU's runtime capabilities.
fn current_cuda_target() -> siphon_kernels::EngineTarget {
    runtime_arch_caps().to_engine_target()
}

/// Cubin selection for constructing operators. Operators keep the resolved functions.
#[derive(Default)]
pub(crate) struct Cubins<'a> {
    replacements: Option<&'a BTreeMap<String, Vec<u8>>>,
    used: RefCell<BTreeSet<&'static str>>,
    jit: crate::jit::JitRegistry,
}

impl<'a> Cubins<'a> {
    /// Creates a cubin loader wired to runtime JIT / override env vars (`SIPHON_JIT_DIR` /
    /// `SIPHON_JIT_CACHE`). Returns a zero-overhead default loader when neither is set.
    pub(crate) fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            replacements: None,
            used: RefCell::default(),
            jit: crate::jit::JitRegistry::from_env()?,
        })
    }

    /// Creates a cubin loader tailored to `profile`.
    ///
    /// Precedence:
    /// 1. Explicit `--kernels` / `SIPHON_JIT_DIR` / `SIPHON_JIT_CACHE` bundle if configured.
    /// 2. Embedded AOT cubins when built with `--features aot-embed`.
    /// 3. Default JIT-first mode: compiles/fetches all modules for `profile` in parallel via
    ///    `siphon_kernels::KernelJitCache` (`~/.cache/siphon/laminar/`) and loads them through
    ///    the generated `manifest.json`.
    pub(crate) fn for_profile(
        profile: &siphon_kernels::ModelKernelProfile,
    ) -> anyhow::Result<Self> {
        let env_jit = crate::jit::JitRegistry::from_env()?;
        if env_jit.is_enabled() || cfg!(feature = "aot-embed") {
            return Ok(Self {
                replacements: None,
                used: RefCell::default(),
                jit: env_jit,
            });
        }
        let target = current_cuda_target();
        let cache = siphon_kernels::KernelJitCache::default_root();
        let report = cache.build_for_profile(&target, profile, true)?;
        if report.cache_misses > 0 {
            eprintln!(
                "[siphon-jit] compiled {misses}/{total} CUDA kernels for {target} ({profile}) in {ms} ms (cached at {dir})",
                misses = report.cache_misses,
                total = report.artifacts.len(),
                target = report.target,
                profile = report.profile,
                ms = report.elapsed_ms,
                dir = cache.root().display(),
            );
        }
        let arch = runtime_arch_caps().arch_name();
        let jit = crate::jit::JitRegistry::from_dir(&report.manifest_dir, &arch, Vec::new())?;
        Ok(Self {
            replacements: None,
            used: RefCell::default(),
            jit,
        })
    }

    /// # Safety
    ///
    /// The replacement cubins must match the ABI and launch contracts of their named modules.
    pub(crate) unsafe fn with_replacements(replacements: &'a BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            replacements: Some(replacements),
            used: RefCell::default(),
            jit: crate::jit::JitRegistry::disabled(),
        }
    }

    pub(crate) fn load(
        &self,
        ctx: &Arc<CudaContext>,
        name: &'static str,
        embedded: Option<&[u8]>,
    ) -> anyhow::Result<Arc<CudaModule>> {
        if let Some(bytes) = self.replacements.and_then(|map| map.get(name)) {
            ensure!(
                bytes.len() >= 64 && bytes.starts_with(b"\x7fELF"),
                "{name}: expected a CUDA cubin (ELF file)"
            );
            self.used.borrow_mut().insert(name);
            return load_module(ctx, name, bytes);
        }
        if let Some(module) = self.jit.load_module_override(ctx, name)? {
            return Ok(module);
        }
        if let Some(bytes) = embedded {
            return load_module(ctx, name, bytes);
        }
        // Default JIT-first fallback for single-module / standalone operator loads.
        let target = current_cuda_target();
        let arch = runtime_arch_caps().arch_name();
        let cache = siphon_kernels::KernelJitCache::default_root();
        let artifact = cache
            .compile_cuda_module(&target, name)
            .with_context(|| format!("JIT-compiling CUDA module `{name}` for {arch}"))?;
        let bytes = std::fs::read(&artifact.artifact_path)
            .with_context(|| format!("reading JIT cubin {}", artifact.artifact_path.display()))?;
        load_module(ctx, name, &bytes)
    }

    /// Loads `fn_name`, checking for a per-function JIT/cubin/PTX override before falling back to
    /// `default_module.load_function(fn_name)`.
    pub(crate) fn load_function(
        &self,
        ctx: &Arc<CudaContext>,
        default_module: &Arc<CudaModule>,
        fn_name: &str,
    ) -> anyhow::Result<CudaFunction> {
        if self.jit.is_enabled()
            && let Some(func) = self.jit.load_function_override(ctx, fn_name)?
        {
            return Ok(func);
        }
        default_module
            .load_function(fn_name)
            .with_context(|| format!("loading kernel {fn_name}"))
    }

    /// Applies `bytes` as `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` unless `manifest.json`
    /// already overrode `max_dynamic_smem` for `fn_name`.
    pub(crate) fn set_default_dynamic_smem(
        &self,
        fn_name: &str,
        func: &CudaFunction,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if !self.jit.has_function_smem_override(fn_name) {
            crate::ops::set_max_dynamic_smem(func, bytes)?;
        }
        Ok(())
    }

    pub(crate) fn check_all_used(&self) -> anyhow::Result<()> {
        if let Some(map) = self.replacements {
            let used = self.used.borrow();
            for name in map.keys() {
                ensure!(used.contains(name.as_str()), "unknown model cubin {name:?}");
            }
        }
        Ok(())
    }
}

pub fn load_module(
    ctx: &Arc<CudaContext>,
    name: &str,
    cubin: &[u8],
) -> anyhow::Result<Arc<CudaModule>> {
    ctx.load_module(Ptx::from_binary(cubin.to_vec()))
        .with_context(|| format!("loading {name}.cubin"))
}

/// Maximum number of parameters a single [`KernelArgs`] launch can carry without heap allocation.
const MAX_KERNEL_ARGS: usize = 64;

/// Arguments for [`KernelArgs::launch_pdl`], stored inline as 8-byte slots so launching a
/// kernel does zero heap allocation. Every parameter of the kernels launched this way is a
/// pointer or a 4-byte scalar, and the driver reads a parameter from the start of its slot,
/// which on a little-endian host holds the value.
pub struct KernelArgs {
    slots: [u64; MAX_KERNEL_ARGS],
    len: usize,
}

impl Default for KernelArgs {
    fn default() -> Self {
        Self {
            slots: [0; MAX_KERNEL_ARGS],
            len: 0,
        }
    }
}

/// Scalar argument types accepted by [`KernelArgs::arg`].
pub trait KernelArg {
    fn push_kernel_arg(self, args: &mut KernelArgs);
}

impl KernelArg for u64 {
    #[inline]
    fn push_kernel_arg(self, args: &mut KernelArgs) {
        args.u64(self);
    }
}

impl KernelArg for u32 {
    #[inline]
    fn push_kernel_arg(self, args: &mut KernelArgs) {
        args.u32(self);
    }
}

impl KernelArg for i32 {
    #[inline]
    fn push_kernel_arg(self, args: &mut KernelArgs) {
        args.i32(self);
    }
}

impl KernelArg for f32 {
    #[inline]
    fn push_kernel_arg(self, args: &mut KernelArgs) {
        args.f32(self);
    }
}

impl KernelArgs {
    #[inline]
    fn push(&mut self, value: u64) -> &mut Self {
        assert!(
            self.len < MAX_KERNEL_ARGS,
            "KernelArgs capacity ({MAX_KERNEL_ARGS}) exceeded"
        );
        self.slots[self.len] = value;
        self.len += 1;
        self
    }

    /// A device buffer. Event tracking is off (see [`Gpu`]), so the guard `device_ptr`
    /// returns does nothing and is dropped at once.
    pub fn ptr<T>(&mut self, x: &impl DevicePtr<T>, stream: &CudaStream) -> &mut Self {
        self.push(x.device_ptr(stream).0)
    }

    pub fn ptr_mut<T>(&mut self, x: &mut impl DevicePtrMut<T>, stream: &CudaStream) -> &mut Self {
        self.push(x.device_ptr_mut(stream).0)
    }

    /// A device buffer, or a null pointer for `None`.
    pub fn opt<T>(&mut self, x: Option<&impl DevicePtr<T>>, stream: &CudaStream) -> &mut Self {
        self.push(x.map_or(0, |x| x.device_ptr(stream).0))
    }

    pub fn opt_mut<T>(
        &mut self,
        x: Option<&mut impl DevicePtrMut<T>>,
        stream: &CudaStream,
    ) -> &mut Self {
        self.push(x.map_or(0, |x| x.device_ptr_mut(stream).0))
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.push(u64::from(v.cast_unsigned()))
    }

    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.push(u64::from(v))
    }

    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.push(u64::from(v.to_bits()))
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.push(v)
    }

    /// Appends any scalar kernel argument (`u64`, `u32`, `i32`, `f32`).
    #[inline]
    pub fn arg<T: KernelArg>(&mut self, v: T) -> &mut Self {
        v.push_kernel_arg(self);
        self
    }

    /// Launches `func` without programmatic stream serialization.
    ///
    /// # Safety
    ///
    /// The arguments must match the kernel's parameters in number, order and type, and
    /// every pointer must stay valid until the kernel finishes.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        func: &CudaFunction,
        cfg: LaunchConfig,
    ) -> anyhow::Result<()> {
        // SAFETY: forwarded to `launch_with_pdl` with `pdl = false`.
        unsafe { self.launch_with_pdl(stream, func, cfg, false) }
    }

    /// Launches `func` with programmatic stream serialization, so it may start before the
    /// previous kernel on `stream` finishes. The kernel must call `pdl_wait()` from
    /// `src/ops/include/pdl.cuh` before it reads anything an earlier kernel writes. The `sm_89`
    /// build launches without it, since Ada has no programmatic dependent launch.
    ///
    /// # Safety
    ///
    /// The arguments must match the kernel's parameters in number, order and type, every
    /// pointer must stay valid until the kernel finishes, and the kernel must keep to the
    /// rule above.
    pub unsafe fn launch_pdl(
        &self,
        stream: &CudaStream,
        func: &CudaFunction,
        cfg: LaunchConfig,
    ) -> anyhow::Result<()> {
        // SAFETY: forwarded to `launch_with_pdl` with `pdl = true`.
        unsafe { self.launch_with_pdl(stream, func, cfg, true) }
    }

    /// Shared launcher for [`Self::launch`] and [`Self::launch_pdl`].
    ///
    /// # Safety
    ///
    /// Same preconditions as [`Self::launch_pdl`] when `pdl` is true, or [`Self::launch`]
    /// otherwise.
    unsafe fn launch_with_pdl(
        &self,
        stream: &CudaStream,
        func: &CudaFunction,
        cfg: LaunchConfig,
        pdl: bool,
    ) -> anyhow::Result<()> {
        let mut params = [ptr::null_mut::<c_void>(); MAX_KERNEL_ARGS];
        for (dst, slot) in params.iter_mut().zip(&self.slots[..self.len]) {
            *dst = ptr::from_ref(slot).cast_mut().cast();
        }
        // SAFETY: zero is a valid bit pattern for the attribute value union.
        let mut value: sys::CUlaunchAttributeValue = unsafe { std::mem::zeroed() };
        value.programmaticStreamSerializationAllowed = 1;
        let mut attr = sys::CUlaunchAttribute {
            id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            value,
        };
        let config = sys::CUlaunchConfig {
            gridDimX: cfg.grid_dim.0,
            gridDimY: cfg.grid_dim.1,
            gridDimZ: cfg.grid_dim.2,
            blockDimX: cfg.block_dim.0,
            blockDimY: cfg.block_dim.1,
            blockDimZ: cfg.block_dim.2,
            sharedMemBytes: cfg.shared_mem_bytes,
            hStream: stream.cu_stream(),
            attrs: &raw mut attr,
            numAttrs: u32::from(pdl && supports_pdl()),
        };
        stream.context().bind_to_thread()?;
        // SAFETY: `params` points at one slot per kernel parameter, which outlive the call;
        // the caller vouches for their types and for the kernel.
        unsafe {
            sys::cuLaunchKernelEx(
                &raw const config,
                func.cu_function(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        }
        .result()?;
        Ok(())
    }
}

/// 128-byte aligned `CUtensorMap` wrapper matching CUDA's `TensorMap` `__grid_constant__`
/// parameter layout (2D TMA descriptors for Blackwell `sm_120a`).
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub(crate) struct TensorMap(sys::CUtensorMap);

impl Default for TensorMap {
    fn default() -> Self {
        // SAFETY: zero-initialized opaque descriptor; overwritten before kernel launch.
        Self(unsafe { std::mem::zeroed() })
    }
}

// SAFETY: `CUtensorMap` is a 128-byte plain-old-data descriptor passed by value via
// `__grid_constant__`.
unsafe impl cudarc::driver::DeviceRepr for TensorMap {}

/// Encodes `[rows, row_bytes]` row-major `u8` device memory into a `SWIZZLE_64B` 2D TMA
/// descriptor with box `[64, box_rows]`. Returns a zeroed placeholder on pre-Blackwell GPUs.
pub(crate) fn encode_tma_2d(
    ptr: u64,
    rows: usize,
    row_bytes: usize,
    box_rows: u32,
) -> anyhow::Result<TensorMap> {
    if is_sm89_mode() {
        return Ok(TensorMap::default());
    }
    let mut tmap = TensorMap::default();
    let global_dim = [u64::try_from(row_bytes)?, u64::try_from(rows)?];
    let global_strides = [u64::try_from(row_bytes)?];
    let box_dim = [64u32, box_rows];
    let element_strides = [1u32, 1u32];
    // SAFETY: `ptr` is 16-byte aligned device memory of shape `[rows, row_bytes]` with
    // `row_bytes % 16 == 0`, and all array lengths match `tensorRank = 2`.
    let res = unsafe {
        sys::cuTensorMapEncodeTiled(
            &raw mut tmap.0,
            sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2,
            ptr as *mut c_void,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            sys::CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
            sys::CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            sys::CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(
        res == sys::CUresult::CUDA_SUCCESS,
        "cuTensorMapEncodeTiled failed: {res:?} (ptr={ptr:#x}, rows={rows}, row_bytes={row_bytes}, box_rows={box_rows})"
    );
    Ok(tmap)
}

/// Captures the work queued by `enqueue` on `stream` into an uploaded CUDA graph, always
/// ending stream capture even if `enqueue` fails so the stream remains usable.
pub(crate) fn capture_graph(
    stream: &Arc<CudaStream>,
    label: &str,
    enqueue: impl FnOnce() -> anyhow::Result<()>,
) -> anyhow::Result<CudaGraph> {
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let enqueued = enqueue();
    // End the capture even when enqueueing failed, so the stream is usable again.
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    enqueued.with_context(|| format!("capturing {label}"))?;
    let graph = graph?.with_context(|| format!("{label} capture recorded no work"))?;
    graph.upload()?;
    Ok(graph)
}

/// Keyed cache of uploaded CUDA graphs (`CudaGraph` does not implement `Debug` or `Send`).
pub(crate) struct GraphCache<K>(HashMap<K, CudaGraph>);

// SAFETY: a CUDA graph executable is launched from any host thread on the stream that
// captured it; callers hold `&mut` access around launches so executions never race.
unsafe impl<K: Send> Send for GraphCache<K> {}

impl<K> Default for GraphCache<K> {
    fn default() -> Self {
        Self(HashMap::new())
    }
}

impl<K> fmt::Debug for GraphCache<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GraphCache").field(&self.0.len()).finish()
    }
}

impl<K: Eq + Hash> GraphCache<K> {
    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.0.retain(|k, _| keep(k));
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.0.contains_key(key)
    }

    pub fn insert(&mut self, key: K, graph: CudaGraph) {
        self.0.insert(key, graph);
    }

    pub fn launch(&self, key: &K) -> anyhow::Result<()> {
        let graph = self.0.get(key).context("cached CUDA graph is missing")?;
        graph.launch()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cc_to_arch_and_arch_name_handle_datacenter_and_blackwell_gpus() {
        assert_eq!(cc_to_arch("8.0"), "sm_80");
        assert_eq!(cc_to_arch("8.6"), "sm_86");
        assert_eq!(cc_to_arch("8.9"), "sm_89");
        assert_eq!(cc_to_arch("9.0"), "sm_90a");
        assert_eq!(cc_to_arch("10.0"), "sm_100a");
        assert_eq!(cc_to_arch("10.3"), "sm_100a");
        assert_eq!(cc_to_arch("12.0"), "sm_120a");
        assert_eq!(cc_to_arch("12.1"), "sm_121a");
        assert_eq!(cc_to_arch("sm_121a"), "sm_121a");
        assert_eq!(parse_cc_from_arch("sm_80"), (8, 0));
        assert_eq!(parse_cc_from_arch("sm_90a"), (9, 0));
        assert_eq!(parse_cc_from_arch("sm_100a"), (10, 0));
        assert_eq!(parse_cc_from_arch("sm_103a"), (10, 3));
        assert_eq!(parse_cc_from_arch("sm_120a"), (12, 0));
        assert_eq!(parse_cc_from_arch("sm_121a"), (12, 1));

        // Ampere A100 (sm_80): no FP8, no PDL, sm89_mode=true, no block-scaled MMA.
        let a100 = GpuArchCaps::from_arch_and_name("sm_80", "NVIDIA A100-SXM4-80GB", None, false);
        assert!(a100.is_sm89_mode());
        assert!(!a100.supports_fp8());
        assert!(!a100.supports_pdl());
        assert!(!a100.supports_wgmma());
        assert!(!a100.supports_tmem_tcgen05());
        assert!(!a100.supports_block_scaled_mma_sync());
        assert!(!a100.cublas_fallback);
        assert!(!a100.cluster16);

        // Hopper H100 / H200 (sm_90a): FP8 + PDL + wgmma, sm89_mode=true (no sm_120a PTX).
        let h100 = GpuArchCaps::from_arch_and_name("sm_90a", "NVIDIA H100 80GB HBM3", None, false);
        assert!(h100.is_sm89_mode());
        assert!(h100.supports_fp8());
        assert!(h100.supports_pdl());
        assert!(h100.supports_wgmma());
        assert!(!h100.supports_tmem_tcgen05());
        assert!(!h100.supports_block_scaled_mma_sync());
        assert!(!h100.cublas_fallback);
        assert!(!h100.cluster16);

        // Blackwell Datacenter B200 (sm_100a): FP8 + PDL + tcgen05/TMEM, sm89_mode=true
        // (must NEVER emit sm_120a block-scaled mma.sync PTX!).
        let b200 = GpuArchCaps::from_arch_and_name("sm_100a", "NVIDIA B200", None, false);
        assert!(b200.is_sm89_mode());
        assert!(b200.supports_fp8());
        assert!(b200.supports_pdl());
        assert!(!b200.supports_wgmma());
        assert!(b200.supports_tmem_tcgen05());
        assert!(!b200.supports_block_scaled_mma_sync());
        assert!(!b200.cublas_fallback);
        assert!(!b200.cluster16);

        // RTX PRO 6000 Blackwell (sm_120a): FP8 + PDL + block-scaled mma.sync + cluster16.
        let pro6000 = GpuArchCaps::from_arch_and_name(
            "sm_120a",
            "NVIDIA RTX PRO 6000 Blackwell",
            None,
            false,
        );
        assert!(!pro6000.is_sm89_mode());
        assert!(pro6000.supports_fp8());
        assert!(pro6000.supports_pdl());
        assert!(!pro6000.supports_wgmma());
        assert!(!pro6000.supports_tmem_tcgen05());
        assert!(pro6000.supports_block_scaled_mma_sync());
        assert!(!pro6000.cublas_fallback);
        assert!(pro6000.cluster16);

        // DGX Spark GB10 (sm_121a): FP8 + PDL + block-scaled mma.sync, no cluster16.
        let spark = GpuArchCaps::from_arch_and_name("sm_121a", "NVIDIA GB10", None, false);
        assert!(!spark.is_sm89_mode());
        assert!(spark.supports_fp8());
        assert!(spark.supports_pdl());
        assert!(spark.supports_block_scaled_mma_sync());
        assert!(!spark.supports_tmem_tcgen05());
        assert!(!spark.cluster16);
        if !cfg!(feature = "aot-embed") && env::var("SIPHON_CUDA_ARCH").is_err() {
            assert_eq!(spark.arch_name(), "sm_121a");
            assert_eq!(h100.arch_name(), "sm_90a");
            assert_eq!(b200.arch_name(), "sm_100a");
        }
    }

    #[test]
    fn parse_proc_meminfo_extracts_total_and_available_bytes() {
        let sample = "\
MemTotal:       131072000 kB
MemFree:         20000000 kB
MemAvailable:   120000000 kB
";
        assert_eq!(
            parse_proc_meminfo(sample),
            Some((131_072_000 * 1024, 120_000_000 * 1024))
        );
    }
}
