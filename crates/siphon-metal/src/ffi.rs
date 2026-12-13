//! Safe RAII Rust wrappers around the Objective-C ARC Metal bridge (`src/metal_bridge.m`).

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    ptr::NonNull,
};

use anyhow::{anyhow, bail, ensure};

use crate::MetalDeviceInfo;

const ERR_BUF_CAP: usize = 4096;

#[repr(C)]
struct RawMetalDeviceInfo {
    name: [c_char; 256],
    max_buffer_length: u64,
    recommended_max_working_set_size: u64,
    has_unified_memory: u32,
    max_threads_per_threadgroup: u32,
}

unsafe extern "C" {
    fn siphon_metal_create_default_device() -> *mut c_void;
    fn siphon_metal_release(handle: *mut c_void);
    fn siphon_metal_device_info(device: *mut c_void, out_info: *mut RawMetalDeviceInfo) -> c_int;
    fn siphon_metal_new_command_queue(device: *mut c_void) -> *mut c_void;
    fn siphon_metal_compile_library(
        device: *mut c_void,
        msl_src: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn siphon_metal_new_pipeline(
        device: *mut c_void,
        library: *mut c_void,
        fn_name: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn siphon_metal_new_buffer(device: *mut c_void, bytes: usize) -> *mut c_void;
    fn siphon_metal_buffer_contents(buffer: *mut c_void) -> *mut c_void;
    fn siphon_metal_cmd_begin(queue: *mut c_void) -> *mut c_void;
    fn siphon_metal_cmd_begin_concurrent(queue: *mut c_void) -> *mut c_void;
    fn siphon_metal_cmd_dispatch(
        cmd: *mut c_void,
        pipeline: *mut c_void,
        bufs: *const *mut c_void,
        offsets: *const usize,
        num_bufs: u32,
        const_bytes: *const c_void,
        const_len: usize,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    );
    fn siphon_metal_cmd_barrier(cmd: *mut c_void);
    fn siphon_metal_cmd_commit_wait(cmd: *mut c_void, err_buf: *mut c_char, err_cap: usize) -> f64;
    fn siphon_metal_cmd_abort(cmd: *mut c_void);
}

fn c_err_string(buf: &[c_char]) -> String {
    // SAFETY: `buf` is always NUL-terminated by `write_err` (or initialized to 0).
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}

/// Retained `id<MTLDevice>` handle.
pub struct MetalDevice {
    raw: NonNull<c_void>,
}

// SAFETY: Metal devices are thread-safe Objective-C objects.
unsafe impl Send for MetalDevice {}
// SAFETY: Metal devices are thread-safe Objective-C objects.
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    /// Creates a handle to the system default Apple Silicon / macOS Metal device.
    pub fn system_default() -> anyhow::Result<Self> {
        // SAFETY: FFI entry point with no preconditions; returns retained handle or NULL.
        let ptr = unsafe { siphon_metal_create_default_device() };
        let raw = NonNull::new(ptr).ok_or_else(|| anyhow!("no Metal GPU device available"))?;
        Ok(Self { raw })
    }

    /// Queries hardware properties of this Metal device.
    pub fn info(&self) -> anyhow::Result<MetalDeviceInfo> {
        let mut raw_info = RawMetalDeviceInfo {
            name: [0; 256],
            max_buffer_length: 0,
            recommended_max_working_set_size: 0,
            has_unified_memory: 0,
            max_threads_per_threadgroup: 0,
        };
        // SAFETY: `self.raw` is a valid retained `MTLDevice` and `raw_info` is writable.
        let rc = unsafe { siphon_metal_device_info(self.raw.as_ptr(), &raw mut raw_info) };
        ensure!(rc == 0, "siphon_metal_device_info failed (rc={rc})");

        let name = c_err_string(&raw_info.name);
        Ok(MetalDeviceInfo {
            name,
            max_buffer_length: raw_info.max_buffer_length,
            recommended_max_working_set_size: raw_info.recommended_max_working_set_size,
            has_unified_memory: raw_info.has_unified_memory != 0,
            max_threads_per_threadgroup: raw_info.max_threads_per_threadgroup,
        })
    }

    /// Creates a new `MTLCommandQueue` on this device.
    pub fn new_command_queue(&self) -> anyhow::Result<MetalCommandQueue> {
        // SAFETY: `self.raw` is a valid retained `MTLDevice`.
        let ptr = unsafe { siphon_metal_new_command_queue(self.raw.as_ptr()) };
        let raw = NonNull::new(ptr).ok_or_else(|| anyhow!("failed to create MTLCommandQueue"))?;
        Ok(MetalCommandQueue { raw })
    }

    /// Compiles an MSL source string at runtime via `[MTLDevice newLibraryWithSource:options:error:]`.
    pub fn compile_library(&self, msl_src: &str) -> anyhow::Result<MetalLibrary> {
        let c_src = CString::new(msl_src).map_err(|e| anyhow!("MSL source contains NUL: {e}"))?;
        let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
        // SAFETY: `self.raw` is a valid device, `c_src` is NUL-terminated, `err_buf` has `ERR_BUF_CAP` bytes.
        let ptr = unsafe {
            siphon_metal_compile_library(
                self.raw.as_ptr(),
                c_src.as_ptr(),
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!("MSL compilation failed: {}", c_err_string(&err_buf));
        };
        Ok(MetalLibrary { raw })
    }

    /// Builds a compute pipeline state for `fn_name` inside `library`.
    pub fn new_pipeline(
        &self,
        library: &MetalLibrary,
        fn_name: &str,
    ) -> anyhow::Result<MetalPipeline> {
        let c_name =
            CString::new(fn_name).map_err(|e| anyhow!("function name contains NUL: {e}"))?;
        let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
        // SAFETY: `self.raw` and `library.raw` are valid retained handles.
        let ptr = unsafe {
            siphon_metal_new_pipeline(
                self.raw.as_ptr(),
                library.raw.as_ptr(),
                c_name.as_ptr(),
                err_buf.as_mut_ptr(),
                ERR_BUF_CAP,
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!(
                "Metal pipeline '{fn_name}' failed: {}",
                c_err_string(&err_buf)
            );
        };
        Ok(MetalPipeline { raw })
    }

    /// Allocates a unified-memory `MTLResourceStorageModeShared` buffer of `bytes` bytes.
    pub fn new_shared_buffer(&self, bytes: usize) -> anyhow::Result<MetalBuffer> {
        // SAFETY: `self.raw` is a valid retained `MTLDevice`.
        let ptr = unsafe { siphon_metal_new_buffer(self.raw.as_ptr(), bytes) };
        let raw = NonNull::new(ptr)
            .ok_or_else(|| anyhow!("failed to allocate Metal shared buffer ({bytes} bytes)"))?;
        // SAFETY: `raw` is a valid shared `MTLBuffer`.
        let contents = unsafe { siphon_metal_buffer_contents(raw.as_ptr()) }.cast::<u8>();
        let contents =
            NonNull::new(contents).ok_or_else(|| anyhow!("MTLBuffer.contents returned null"))?;
        Ok(MetalBuffer {
            raw,
            contents,
            byte_len: bytes,
        })
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was retained via `CFBridgingRetain` and is released once on Drop.
        unsafe { siphon_metal_release(self.raw.as_ptr()) };
    }
}

/// Retained `id<MTLCommandQueue>` handle.
pub struct MetalCommandQueue {
    raw: NonNull<c_void>,
}

// SAFETY: Metal command queues are thread-safe.
unsafe impl Send for MetalCommandQueue {}

impl MetalCommandQueue {
    /// Begins a single batched `MTLCommandBuffer` + serial `MTLComputeCommandEncoder`
    /// (`MTLDispatchTypeSerial`). Metal's hazard tracker guarantees buffer ordering between
    /// consecutive dispatches automatically without explicit `memoryBarrierWithScope:` calls.
    pub fn begin_batch(&self) -> anyhow::Result<MetalCommandBatch> {
        // SAFETY: `self.raw` is a valid retained `MTLCommandQueue`.
        let ptr = unsafe { siphon_metal_cmd_begin(self.raw.as_ptr()) };
        let raw =
            NonNull::new(ptr).ok_or_else(|| anyhow!("failed to begin Metal command batch"))?;
        Ok(MetalCommandBatch {
            raw: Some(raw),
            is_concurrent: false,
            emit_serial_barriers: false,
        })
    }

    /// Begins a single batched `MTLCommandBuffer` + concurrent `MTLComputeCommandEncoder`
    /// (`MTLDispatchTypeConcurrent`). Independent dispatches overlap across GPU cores; callers
    /// must insert explicit [`MetalCommandBatch::barrier`] calls at true buffer dependencies.
    pub fn begin_concurrent_batch(&self) -> anyhow::Result<MetalCommandBatch> {
        // SAFETY: `self.raw` is a valid retained `MTLCommandQueue`.
        let ptr = unsafe { siphon_metal_cmd_begin_concurrent(self.raw.as_ptr()) };
        let raw = NonNull::new(ptr)
            .ok_or_else(|| anyhow!("failed to begin concurrent Metal command batch"))?;
        Ok(MetalCommandBatch {
            raw: Some(raw),
            is_concurrent: true,
            emit_serial_barriers: false,
        })
    }

    /// Begins a serial batch that still emits explicit `MTLBarrierScopeBuffers` calls on
    /// [`MetalCommandBatch::barrier`] (useful for A/B benchmarking).
    pub fn begin_serial_barrier_batch(&self) -> anyhow::Result<MetalCommandBatch> {
        let mut batch = self.begin_batch()?;
        batch.emit_serial_barriers = true;
        Ok(batch)
    }
}

impl Drop for MetalCommandQueue {
    fn drop(&mut self) {
        // SAFETY: Retained handle released once on Drop.
        unsafe { siphon_metal_release(self.raw.as_ptr()) };
    }
}

/// Retained `id<MTLLibrary>` handle compiled from MSL source.
pub struct MetalLibrary {
    raw: NonNull<c_void>,
}

// SAFETY: Compiled Metal libraries are immutable and thread-safe.
unsafe impl Send for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        // SAFETY: Retained handle released once on Drop.
        unsafe { siphon_metal_release(self.raw.as_ptr()) };
    }
}

/// Retained `id<MTLComputePipelineState>` handle.
pub struct MetalPipeline {
    raw: NonNull<c_void>,
}

// SAFETY: Compute pipeline states are immutable and thread-safe.
unsafe impl Send for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        // SAFETY: Retained handle released once on Drop.
        unsafe { siphon_metal_release(self.raw.as_ptr()) };
    }
}

/// Unified-memory `MTLResourceStorageModeShared` buffer supporting zero-copy CPU↔GPU access.
pub struct MetalBuffer {
    raw: NonNull<c_void>,
    contents: NonNull<u8>,
    byte_len: usize,
}

// SAFETY: Exclusive ownership guarantees synchronized host access outside active GPU execution.
unsafe impl Send for MetalBuffer {}

impl MetalBuffer {
    /// Logical allocated byte length.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Raw opaque `MTLBuffer` handle for command encoding.
    #[must_use]
    pub const fn raw_handle(&self) -> *mut c_void {
        self.raw.as_ptr()
    }

    /// Copies a typed `Copy` slice (`f32`, `u32`, `Q4Block`, ...) directly into unified memory.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> anyhow::Result<()> {
        self.write_slice_at(0, data)
    }

    /// Copies a typed `Copy` slice into unified memory starting at `byte_offset`.
    pub fn write_slice_at<T: Copy>(
        &mut self,
        byte_offset: usize,
        data: &[T],
    ) -> anyhow::Result<()> {
        let bytes = std::mem::size_of_val(data);
        ensure!(
            byte_offset.saturating_add(bytes) <= self.byte_len,
            "MetalBuffer write overflow: [{byte_offset}..{}) > {}",
            byte_offset.saturating_add(bytes),
            self.byte_len
        );
        if bytes > 0 {
            // SAFETY: Source and destination do not overlap and fit within `self.byte_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    self.contents.as_ptr().add(byte_offset),
                    bytes,
                );
            }
        }
        Ok(())
    }

    /// Direct read-only byte view into unified memory (caller must ensure no GPU work writes it).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.contents` is valid for `self.byte_len` contiguous readable bytes.
        unsafe { std::slice::from_raw_parts(self.contents.as_ptr(), self.byte_len) }
    }

    /// Direct mutable byte view into unified memory (caller must ensure no GPU work accesses it).
    #[must_use]
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` guarantees synchronized host access outside GPU execution,
        // and `self.contents` is valid for `self.byte_len` contiguous bytes.
        unsafe { std::slice::from_raw_parts_mut(self.contents.as_ptr(), self.byte_len) }
    }

    /// Zero-fills the entire unified-memory buffer.
    pub fn zero_fill(&mut self) {
        if self.byte_len > 0 {
            // SAFETY: `self.contents` is valid for `self.byte_len` writable bytes.
            unsafe {
                std::ptr::write_bytes(self.contents.as_ptr(), 0, self.byte_len);
            }
        }
    }

    /// Reads `len` `f32` elements starting at `byte_offset` directly from unified memory.
    pub fn read_f32_at(&self, byte_offset: usize, len: usize) -> anyhow::Result<Vec<f32>> {
        let byte_size = len.saturating_mul(4);
        ensure!(
            byte_offset.saturating_add(byte_size) <= self.byte_len,
            "MetalBuffer read_f32_at overflow: [{byte_offset}..{}) > {}",
            byte_offset.saturating_add(byte_size),
            self.byte_len
        );
        let mut out = vec![0.0_f32; len];
        if byte_size > 0 {
            // SAFETY: Range checked within `self.byte_len`, non-overlapping copy into `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.contents.as_ptr().add(byte_offset),
                    out.as_mut_ptr().cast::<u8>(),
                    byte_size,
                );
            }
        }
        Ok(out)
    }

    /// Reads `len` `u32` elements starting at `byte_offset` directly from unified memory.
    pub fn read_u32_at(&self, byte_offset: usize, len: usize) -> anyhow::Result<Vec<u32>> {
        let byte_size = len.saturating_mul(4);
        ensure!(
            byte_offset.saturating_add(byte_size) <= self.byte_len,
            "MetalBuffer read_u32_at overflow: [{byte_offset}..{}) > {}",
            byte_offset.saturating_add(byte_size),
            self.byte_len
        );
        let mut out = vec![0u32; len];
        if byte_size > 0 {
            // SAFETY: Range checked within `self.byte_len`, non-overlapping copy into `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.contents.as_ptr().add(byte_offset),
                    out.as_mut_ptr().cast::<u8>(),
                    byte_size,
                );
            }
        }
        Ok(out)
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        // SAFETY: Retained handle released once on Drop.
        unsafe { siphon_metal_release(self.raw.as_ptr()) };
    }
}

/// Active single-command-buffer compute encoder batch.
pub struct MetalCommandBatch {
    raw: Option<NonNull<c_void>>,
    is_concurrent: bool,
    emit_serial_barriers: bool,
}

impl MetalCommandBatch {
    /// Encodes a compute kernel dispatch into the current command encoder.
    pub fn dispatch<P: Copy>(
        &mut self,
        pipeline: &MetalPipeline,
        buffers: &[(*mut c_void, usize)],
        params: &P,
        grid: (u32, u32, u32),
        threadgroup: (u32, u32, u32),
    ) -> anyhow::Result<()> {
        let cmd = self
            .raw
            .ok_or_else(|| anyhow!("MetalCommandBatch already committed"))?;
        let mut handles = [std::ptr::null_mut::<c_void>(); 16];
        let mut offsets = [0usize; 16];
        ensure!(
            buffers.len() <= handles.len(),
            "too many Metal buffer bindings ({})",
            buffers.len()
        );
        for (i, &(h, off)) in buffers.iter().enumerate() {
            handles[i] = h;
            offsets[i] = off;
        }
        let num_bufs = u32::try_from(buffers.len()).expect("buffer count fits u32");
        // SAFETY: All buffer handles and pipeline are valid retained objects for the duration of
        // the command batch; `params` is copied synchronously by `[MTLComputeCommandEncoder setBytes:]`.
        unsafe {
            siphon_metal_cmd_dispatch(
                cmd.as_ptr(),
                pipeline.raw.as_ptr(),
                handles.as_ptr(),
                offsets.as_ptr(),
                num_bufs,
                std::ptr::from_ref(params).cast::<c_void>(),
                std::mem::size_of::<P>(),
                grid.0.max(1),
                grid.1.max(1),
                grid.2.max(1),
                threadgroup.0.max(1),
                threadgroup.1.max(1),
                threadgroup.2.max(1),
            );
        }
        Ok(())
    }

    /// Inserts a device buffer memory barrier (`MTLBarrierScopeBuffers`) between dispatches
    /// when encoding a concurrent encoder (no-op on tracked serial encoders where Metal's
    /// hardware hazard tracker orders dependent dispatches automatically).
    pub fn barrier(&mut self) -> anyhow::Result<()> {
        let cmd = self
            .raw
            .ok_or_else(|| anyhow!("MetalCommandBatch already committed"))?;
        if self.is_concurrent || self.emit_serial_barriers {
            // SAFETY: `cmd` is an active compute encoder.
            unsafe { siphon_metal_cmd_barrier(cmd.as_ptr()) };
        }
        Ok(())
    }

    /// Ends encoding, commits the command buffer, waits for GPU completion, and returns the
    /// GPU execution duration in seconds (`GPUEndTime - GPUStartTime` when available, or wall time).
    pub fn commit_and_wait(mut self) -> anyhow::Result<f64> {
        let cmd = self
            .raw
            .take()
            .ok_or_else(|| anyhow!("MetalCommandBatch already committed"))?;
        let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
        // SAFETY: `cmd` is consumed and freed by `siphon_metal_cmd_commit_wait`.
        let secs = unsafe {
            siphon_metal_cmd_commit_wait(cmd.as_ptr(), err_buf.as_mut_ptr(), ERR_BUF_CAP)
        };
        if secs < 0.0 {
            bail!("Metal GPU execution error: {}", c_err_string(&err_buf));
        }
        Ok(secs)
    }
}

impl Drop for MetalCommandBatch {
    fn drop(&mut self) {
        if let Some(cmd) = self.raw.take() {
            // SAFETY: Uncommitted batch is cleanly ended and released without leaks.
            unsafe { siphon_metal_cmd_abort(cmd.as_ptr()) };
        }
    }
}
