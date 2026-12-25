//! Safe Rust wrappers around the zero-Xcode Objective-C++ Metal bridge (`bridge.mm`).
//!
//! Uses `MTLResourceStorageModeShared` unified-memory buffers and single-command-buffer
//! compute encoding so an entire 40-block forward pass submits in one GPU command buffer.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    ptr::NonNull,
    slice,
    sync::Arc,
};

use anyhow::{Result, bail, ensure};
use memmap2::Mmap;

#[repr(C)]
struct SiphonMetalDevice {
    _private: [u8; 0],
}

#[repr(C)]
struct SiphonMetalLibrary {
    _private: [u8; 0],
}

#[repr(C)]
struct SiphonMetalPipeline {
    _private: [u8; 0],
}

#[repr(C)]
struct SiphonMetalBuffer {
    _private: [u8; 0],
}

#[repr(C)]
struct SiphonMetalCmd {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMetalFnConst {
    index: u32,
    kind: u32,
    bits: u32,
}

/// Compile-time Metal `[[function_constant(index)]]` specialization value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MetalFnConstant {
    /// `constant bool ... [[function_constant(index)]]`
    Bool(u32, bool),
    /// `constant uint ... [[function_constant(index)]]`
    U32(u32, u32),
    /// `constant int ... [[function_constant(index)]]`
    I32(u32, i32),
    /// `constant float ... [[function_constant(index)]]`
    F32(u32, f32),
}

impl MetalFnConstant {
    const fn to_raw(self) -> RawMetalFnConst {
        match self {
            Self::Bool(index, v) => RawMetalFnConst {
                index,
                kind: 0,
                bits: v as u32,
            },
            Self::U32(index, v) => RawMetalFnConst {
                index,
                kind: 1,
                bits: v,
            },
            Self::I32(index, v) => RawMetalFnConst {
                index,
                kind: 2,
                bits: v.cast_unsigned(),
            },
            Self::F32(index, v) => RawMetalFnConst {
                index,
                kind: 3,
                bits: v.to_bits(),
            },
        }
    }
}

unsafe extern "C" {
    fn siphon_metal_device_create(err_buf: *mut c_char, err_cap: usize) -> *mut SiphonMetalDevice;
    fn siphon_metal_device_destroy(dev: *mut SiphonMetalDevice);
    fn siphon_metal_device_name(
        dev: *const SiphonMetalDevice,
        out_buf: *mut c_char,
        out_cap: usize,
    ) -> usize;
    fn siphon_metal_device_recommended_working_set_bytes(dev: *const SiphonMetalDevice) -> u64;

    fn siphon_metal_compile_source(
        dev: *const SiphonMetalDevice,
        src: *const c_char,
        src_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalLibrary;
    fn siphon_metal_library_is_metal4(lib: *const SiphonMetalLibrary) -> bool;
    fn siphon_metal_library_archive_loaded(lib: *const SiphonMetalLibrary) -> bool;
    fn siphon_metal_library_flush_archive(lib: *mut SiphonMetalLibrary);
    fn siphon_metal_library_destroy(lib: *mut SiphonMetalLibrary);

    fn siphon_metal_pipeline_create(
        dev: *const SiphonMetalDevice,
        lib: *const SiphonMetalLibrary,
        fn_name: *const c_char,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalPipeline;
    fn siphon_metal_pipeline_create_opts(
        dev: *const SiphonMetalDevice,
        lib: *const SiphonMetalLibrary,
        fn_name: *const c_char,
        tg_mult_simd: u32,
        max_tg: u32,
        immutable_buf_mask: u32,
        consts: *const RawMetalFnConst,
        num_consts: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalPipeline;
    fn siphon_metal_pipeline_destroy(pso: *mut SiphonMetalPipeline);

    fn getpagesize() -> c_int;

    fn siphon_metal_buffer_alloc(
        dev: *const SiphonMetalDevice,
        bytes: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalBuffer;
    fn siphon_metal_buffer_alloc_readonly(
        dev: *const SiphonMetalDevice,
        bytes: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalBuffer;
    fn siphon_metal_buffer_wrap_nocopy(
        dev: *const SiphonMetalDevice,
        ptr: *mut c_void,
        aligned_len: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalBuffer;
    fn siphon_metal_buffer_destroy(buf: *mut SiphonMetalBuffer);
    fn siphon_metal_buffer_contents(buf: *const SiphonMetalBuffer) -> *mut c_void;
    fn siphon_metal_buffer_length(buf: *const SiphonMetalBuffer) -> usize;

    fn siphon_metal_cmd_begin(
        dev: *const SiphonMetalDevice,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalCmd;
    fn siphon_metal_cmd_begin_concurrent(
        dev: *const SiphonMetalDevice,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut SiphonMetalCmd;
    fn siphon_metal_cmd_memory_barrier(cmd: *mut SiphonMetalCmd);
    fn siphon_metal_cmd_dispatch(
        cmd: *mut SiphonMetalCmd,
        pso: *const SiphonMetalPipeline,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
        buffers: *const *const SiphonMetalBuffer,
        offsets: *const u64,
        num_buffers: u32,
        push_bytes: *const c_void,
        push_len: u32,
        push_index: u32,
    );
    fn siphon_metal_cmd_copy_buffer(
        cmd: *mut SiphonMetalCmd,
        src: *const SiphonMetalBuffer,
        src_offset: u64,
        dst: *const SiphonMetalBuffer,
        dst_offset: u64,
        size: u64,
    );
    fn siphon_metal_cmd_commit_and_wait(
        cmd: *mut SiphonMetalCmd,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn siphon_metal_cmd_commit_and_wait_timed(
        cmd: *mut SiphonMetalCmd,
        out_gpu_secs: *mut f64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn siphon_metal_cmd_commit_async(
        cmd: *mut SiphonMetalCmd,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn siphon_metal_device_wait_async(
        dev: *const SiphonMetalDevice,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
}

fn decode_err(buf: &[c_char]) -> String {
    // SAFETY: `bridge.mm` always null-terminates `err_buf` when writing an error.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Handle to the system default Apple Silicon Metal device and command queue.
pub struct MetalDevice {
    raw: NonNull<SiphonMetalDevice>,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe Apple Metal objects.
unsafe impl Send for MetalDevice {}
// SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe Apple Metal objects.
unsafe impl Sync for MetalDevice {}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `siphon_metal_device_create`.
        unsafe { siphon_metal_device_destroy(self.raw.as_ptr()) };
    }
}

impl MetalDevice {
    /// Opens the system default Metal GPU device.
    ///
    /// # Errors
    ///
    /// Returns an error if no Metal GPU or command queue is available.
    pub fn system_default() -> Result<Self> {
        let mut err = [0 as c_char; 512];
        // SAFETY: valid writable error buffer.
        let ptr = unsafe { siphon_metal_device_create(err.as_mut_ptr(), err.len()) };
        let Some(raw) = NonNull::new(ptr) else {
            bail!("Metal device init failed: {}", decode_err(&err));
        };
        Ok(Self { raw })
    }

    /// Marketing name of the Metal GPU (e.g. `"Apple M5 Max"`).
    #[must_use]
    pub fn name(&self) -> String {
        let mut buf = [0 as c_char; 256];
        // SAFETY: `self.raw` is valid and `buf` is writable.
        let _ = unsafe { siphon_metal_device_name(self.raw.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        // SAFETY: `siphon_metal_device_name` always null-terminates `buf`.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Recommended maximum GPU working set in bytes.
    #[must_use]
    pub fn recommended_working_set_bytes(&self) -> u64 {
        // SAFETY: `self.raw` is valid.
        unsafe { siphon_metal_device_recommended_working_set_bytes(self.raw.as_ptr()) }
    }

    /// Compiles an MSL 3.1 source string into a Metal shader library.
    ///
    /// # Errors
    ///
    /// Returns an error with the Metal shader compiler diagnostic on failure.
    pub fn compile_source(&self, source: &str) -> Result<MetalLibrary> {
        let mut err = [0 as c_char; 4096];
        // SAFETY: valid device, source pointer/length, and writable error buffer.
        let ptr = unsafe {
            siphon_metal_compile_source(
                self.raw.as_ptr(),
                source.as_ptr().cast::<c_char>(),
                source.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!("Metal shader compilation failed: {}", decode_err(&err));
        };
        Ok(MetalLibrary { raw })
    }

    /// Builds a compute pipeline state for kernel function `name` in `lib`.
    ///
    /// # Errors
    ///
    /// Returns an error if the function does not exist or pipeline creation fails.
    pub fn create_pipeline(&self, lib: &MetalLibrary, name: &str) -> Result<MetalPipeline> {
        let cname = CString::new(name)?;
        let mut err = [0 as c_char; 1024];
        // SAFETY: valid device, library, null-terminated function name, and error buffer.
        let ptr = unsafe {
            siphon_metal_pipeline_create(
                self.raw.as_ptr(),
                lib.raw.as_ptr(),
                cname.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!(
                "Metal pipeline creation failed for `{name}`: {}",
                decode_err(&err)
            );
        };
        Ok(MetalPipeline { raw })
    }

    /// Builds a compute pipeline state with explicit `MTLComputePipelineDescriptor` hints
    /// (`threadGroupSizeIsMultipleOfThreadExecutionWidth`, `maxTotalThreadsPerThreadgroup`,
    /// `MTLBufferMutabilityImmutable` bitmask, and optional `[[function_constant]]` values).
    ///
    /// # Errors
    ///
    /// Returns an error if the function does not exist or pipeline creation fails.
    pub fn create_pipeline_with_opts(
        &self,
        lib: &MetalLibrary,
        name: &str,
        tg_mult_simd: bool,
        max_tg: u32,
        immutable_buf_mask: u32,
        consts: &[MetalFnConstant],
    ) -> Result<MetalPipeline> {
        let cname = CString::new(name)?;
        let mut err = [0 as c_char; 1024];
        let raw_consts: Vec<RawMetalFnConst> = consts
            .iter()
            .copied()
            .map(MetalFnConstant::to_raw)
            .collect();
        let const_ptr = if raw_consts.is_empty() {
            std::ptr::null()
        } else {
            raw_consts.as_ptr()
        };
        // SAFETY: valid device, library, null-terminated function name, const slice, and error buffer.
        let ptr = unsafe {
            siphon_metal_pipeline_create_opts(
                self.raw.as_ptr(),
                lib.raw.as_ptr(),
                cname.as_ptr(),
                u32::from(tg_mult_simd),
                max_tg,
                immutable_buf_mask,
                const_ptr,
                u32::try_from(raw_consts.len()).unwrap_or(0),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!(
                "Metal specialized pipeline creation failed for `{name}`: {}",
                decode_err(&err)
            );
        };
        Ok(MetalPipeline { raw })
    }

    /// Allocates a shared unified-memory `MTLBuffer` of `bytes` bytes (zero-initialized).
    ///
    /// # Errors
    ///
    /// Returns an error if Metal allocation fails.
    pub fn alloc_buffer(&self, bytes: usize) -> Result<MetalBuffer> {
        let mut err = [0 as c_char; 512];
        // SAFETY: valid device and error buffer.
        let ptr = unsafe {
            siphon_metal_buffer_alloc(self.raw.as_ptr(), bytes, err.as_mut_ptr(), err.len())
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!("Metal buffer allocation failed: {}", decode_err(&err));
        };
        Ok(MetalBuffer {
            backing: Arc::new(MetalBufferBacking {
                raw,
                backing_mmap: None,
            }),
            base_offset: 0,
            len: bytes,
        })
    }

    /// Wraps a read-only page-aligned [`Mmap`] directly as a zero-copy `MTLBuffer`
    /// (`newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared:deallocator:nil`).
    ///
    /// Keeps `mmap` alive for the lifetime of the returned [`MetalBuffer`] and destroys the
    /// `MTLBuffer` before dropping the `Arc<Mmap>`.
    ///
    /// # Errors
    ///
    /// Returns an error if the mapping is empty, not page-aligned, or Metal rejects the pointer.
    pub fn buffer_from_mmap_nocopy(&self, mmap: Arc<Mmap>) -> Result<MetalBuffer> {
        ensure!(
            !mmap.is_empty(),
            "cannot wrap empty Mmap as zero-copy MetalBuffer"
        );
        // SAFETY: POSIX `getpagesize()` is thread-safe and has no preconditions.
        let page_size = usize::try_from(unsafe { getpagesize() })
            .unwrap_or(16_384)
            .max(4096);
        let ptr = mmap.as_ptr();
        ensure!(
            (ptr as usize).is_multiple_of(page_size),
            "Mmap base pointer {ptr:p} is not page-aligned (page_size={page_size})"
        );
        let aligned_len = mmap.len().next_multiple_of(page_size).max(page_size);
        let mut err = [0 as c_char; 512];
        // SAFETY: `mmap` covers `mmap.len()` bytes mapped in page-sized chunks up to `aligned_len`,
        // remains pinned at `ptr` for the entire lifetime of `Arc<Mmap>`, and `Drop for MetalBuffer`
        // destroys the `MTLBuffer` before `backing_mmap` is dropped.
        let raw_ptr = unsafe {
            siphon_metal_buffer_wrap_nocopy(
                self.raw.as_ptr(),
                ptr.cast_mut().cast::<c_void>(),
                aligned_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(raw) = NonNull::new(raw_ptr) else {
            bail!(
                "Metal zero-copy mmap buffer creation failed: {}",
                decode_err(&err)
            );
        };
        let len = mmap.len();
        Ok(MetalBuffer {
            backing: Arc::new(MetalBufferBacking {
                raw,
                backing_mmap: Some(mmap),
            }),
            base_offset: 0,
            len,
        })
    }

    /// Allocates a shared unified-memory `MTLBuffer` populated from `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal allocation fails.
    pub fn buffer_from_bytes(&self, data: &[u8]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_buffer(data.len())?;
        buf.as_bytes_mut().copy_from_slice(data);
        Ok(buf)
    }

    /// Allocates an untracked read-only shared `MTLBuffer`
    /// (`MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`) populated from
    /// `data` — ideal for immutable model weights that cannot be zero-copy mmap-sliced.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal allocation fails.
    pub fn buffer_from_bytes_readonly(&self, data: &[u8]) -> Result<MetalBuffer> {
        let mut err = [0 as c_char; 512];
        // SAFETY: valid device and error buffer.
        let ptr = unsafe {
            siphon_metal_buffer_alloc_readonly(
                self.raw.as_ptr(),
                data.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!(
                "Metal readonly buffer allocation failed: {}",
                decode_err(&err)
            );
        };
        let mut buf = MetalBuffer {
            backing: Arc::new(MetalBufferBacking {
                raw,
                backing_mmap: None,
            }),
            base_offset: 0,
            len: data.len(),
        };
        buf.as_bytes_mut().copy_from_slice(data);
        Ok(buf)
    }

    /// Allocates a shared unified-memory `MTLBuffer` populated from a slice of `f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal allocation fails.
    pub fn buffer_from_f32(&self, data: &[f32]) -> Result<MetalBuffer> {
        // SAFETY: `f32` has no invalid bit patterns; byte slice length is exact.
        let bytes = unsafe {
            slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.buffer_from_bytes(bytes)
    }

    /// Waits for any in-flight command buffer submitted via [`MetalCmdEncoder::commit_async`].
    pub fn wait_async(&self) -> Result<()> {
        let mut err = [0 as c_char; 512];
        // SAFETY: `self.raw` is valid for `&self`.
        let rc = unsafe {
            siphon_metal_device_wait_async(self.raw.as_ptr(), err.as_mut_ptr(), err.len())
        };
        if rc != 0 {
            bail!("Metal async GPU wait failed: {}", decode_err(&err));
        }
        Ok(())
    }

    /// Begins a batched command buffer with a single serial compute encoder.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal fails to allocate a command buffer or encoder.
    pub fn begin_cmd(&self) -> Result<MetalCmdEncoder> {
        let mut err = [0 as c_char; 512];
        // SAFETY: valid device and error buffer.
        let ptr = unsafe { siphon_metal_cmd_begin(self.raw.as_ptr(), err.as_mut_ptr(), err.len()) };
        let Some(raw) = NonNull::new(ptr) else {
            bail!("Metal command encoder begin failed: {}", decode_err(&err));
        };
        Ok(MetalCmdEncoder {
            raw: Some(raw),
            is_concurrent: false,
        })
    }

    /// Begins a batched command buffer with a concurrent compute encoder
    /// (`MTLDispatchTypeConcurrent`). Callers must insert [`MetalCmdEncoder::memory_barrier`]
    /// between dependent dispatches.
    ///
    /// # Errors
    ///
    /// Returns an error if Metal fails to allocate a command buffer or encoder.
    pub fn begin_cmd_concurrent(&self) -> Result<MetalCmdEncoder> {
        let mut err = [0 as c_char; 512];
        // SAFETY: valid device and error buffer.
        let ptr = unsafe {
            siphon_metal_cmd_begin_concurrent(self.raw.as_ptr(), err.as_mut_ptr(), err.len())
        };
        let Some(raw) = NonNull::new(ptr) else {
            bail!(
                "Metal concurrent command encoder begin failed: {}",
                decode_err(&err)
            );
        };
        Ok(MetalCmdEncoder {
            raw: Some(raw),
            is_concurrent: true,
        })
    }
}

/// Compiled Metal shader library (`MTLLibrary`).
pub struct MetalLibrary {
    raw: NonNull<SiphonMetalLibrary>,
}

impl MetalLibrary {
    /// Flushes any newly compiled PSOs in this library's `MTLBinaryArchive` cache to disk.
    pub fn flush_archive(&self) {
        // SAFETY: `self.raw` is a live `SiphonMetalLibrary` owned by `self`.
        unsafe { siphon_metal_library_flush_archive(self.raw.as_ptr()) };
    }

    /// Returns `true` when this library was compiled with Metal 4.0 (`__METAL_VERSION__ >= 400`)
    /// on an Apple10+ GPU with hardware Neural Accelerators.
    #[must_use]
    pub fn is_metal4(&self) -> bool {
        // SAFETY: `self.raw` is a live `SiphonMetalLibrary` owned by `self`.
        unsafe { siphon_metal_library_is_metal4(self.raw.as_ptr()) }
    }

    /// Returns `true` when an existing on-disk `MTLBinaryArchive` cache was loaded for this library.
    #[must_use]
    pub fn archive_loaded(&self) -> bool {
        // SAFETY: `self.raw` is a live `SiphonMetalLibrary` owned by `self`.
        unsafe { siphon_metal_library_archive_loaded(self.raw.as_ptr()) }
    }
}

// SAFETY: `MTLLibrary` is immutable and thread-safe.
unsafe impl Send for MetalLibrary {}
// SAFETY: `MTLLibrary` is immutable and thread-safe.
unsafe impl Sync for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `siphon_metal_compile_source`.
        unsafe { siphon_metal_library_destroy(self.raw.as_ptr()) };
    }
}

/// Compiled Metal compute pipeline (`MTLComputePipelineState`).
pub struct MetalPipeline {
    raw: NonNull<SiphonMetalPipeline>,
}

// SAFETY: `MTLComputePipelineState` is immutable and thread-safe.
unsafe impl Send for MetalPipeline {}
// SAFETY: `MTLComputePipelineState` is immutable and thread-safe.
unsafe impl Sync for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `siphon_metal_pipeline_create`.
        unsafe { siphon_metal_pipeline_destroy(self.raw.as_ptr()) };
    }
}

struct MetalBufferBacking {
    raw: NonNull<SiphonMetalBuffer>,
    // Dropped AFTER `Drop::drop` runs `siphon_metal_buffer_destroy`, guaranteeing the `MTLBuffer`
    // never outlives its backing `Mmap`.
    backing_mmap: Option<Arc<Mmap>>,
}

// SAFETY: ownership follows Rust borrowing rules; GPU execution synchronizes via `commit_and_wait`.
unsafe impl Send for MetalBufferBacking {}
// SAFETY: shared read access is safe when no GPU write is in flight.
unsafe impl Sync for MetalBufferBacking {}

impl Drop for MetalBufferBacking {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `siphon_metal_buffer_alloc` or
        // `siphon_metal_buffer_wrap_nocopy`. Runs BEFORE `backing_mmap` drops.
        unsafe { siphon_metal_buffer_destroy(self.raw.as_ptr()) };
    }
}

/// Shared unified-memory `MTLBuffer` (or zero-copy read-only sub-slice view) readable and
/// writable directly by both CPU and GPU.
pub struct MetalBuffer {
    backing: Arc<MetalBufferBacking>,
    base_offset: u64,
    len: usize,
}

impl MetalBuffer {
    /// Returns `true` when this buffer wraps a zero-copy read-only `Mmap` directly.
    #[must_use]
    pub fn is_mmap_nocopy(&self) -> bool {
        self.backing.backing_mmap.is_some()
    }

    /// Byte offset of this view inside the underlying `MTLBuffer`.
    #[must_use]
    pub const fn base_offset(&self) -> u64 {
        self.base_offset
    }

    /// Creates a zero-copy read-only sub-view covering `byte_offset..byte_offset + len` inside
    /// `self`, sharing the underlying `MTLBuffer` (and any `Arc<Mmap>`).
    ///
    /// # Errors
    ///
    /// Returns an error if the range exceeds `self.len()`.
    pub fn slice_readonly(&self, byte_offset: u64, len: usize) -> Result<Self> {
        let end = byte_offset
            .checked_add(len as u64)
            .ok_or_else(|| anyhow::anyhow!("MetalBuffer slice range overflow"))?;
        ensure!(
            end <= self.len as u64,
            "MetalBuffer slice {byte_offset}..+{len} exceeds length {}",
            self.len
        );
        Ok(Self {
            backing: Arc::clone(&self.backing),
            base_offset: self.base_offset + byte_offset,
            len,
        })
    }

    /// Logical byte length requested when creating the buffer.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer has zero logical length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Backing `MTLBuffer` allocated byte length.
    #[must_use]
    pub fn capacity(&self) -> usize {
        // SAFETY: `self.backing.raw` is valid.
        unsafe { siphon_metal_buffer_length(self.backing.raw.as_ptr()) }
    }

    /// Direct CPU read view into unified memory (valid when no GPU write is in flight).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `MTLResourceStorageModeShared` buffer contents are valid for `self.base_offset + self.len` bytes.
        let ptr = unsafe {
            siphon_metal_buffer_contents(self.backing.raw.as_ptr())
                .cast::<u8>()
                .add(self.base_offset as usize)
        };
        // SAFETY: `ptr` is non-null and bounded by `self.len`.
        unsafe { slice::from_raw_parts(ptr, self.len) }
    }

    /// Direct CPU write view into unified memory (valid when no GPU command buffer is in flight).
    ///
    /// # Panics
    ///
    /// Panics if this buffer wraps a read-only zero-copy `Mmap` or shared sub-slice.
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        assert!(
            self.backing.backing_mmap.is_none()
                && self.base_offset == 0
                && Arc::strong_count(&self.backing) == 1,
            "cannot mutably borrow read-only or shared MetalBuffer"
        );
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: exclusive `&mut self` with strong_count == 1 guarantees no aliasing.
        let ptr = unsafe { siphon_metal_buffer_contents(self.backing.raw.as_ptr()) };
        // SAFETY: `ptr` is non-null for non-empty Metal shared buffers.
        unsafe { slice::from_raw_parts_mut(ptr.cast::<u8>(), self.len) }
    }

    /// Direct CPU read view as `&[f32]`.
    ///
    /// # Panics
    ///
    /// Panics if `self.len()` or `self.base_offset()` is not a multiple of 4.
    #[must_use]
    pub fn as_f32(&self) -> &[f32] {
        assert!(
            self.len.is_multiple_of(4) && self.base_offset.is_multiple_of(4),
            "MetalBuffer length {} / offset {} not multiple of 4",
            self.len,
            self.base_offset
        );
        if self.len == 0 {
            return &[];
        }
        // SAFETY: Metal shared buffers are page-aligned and `base_offset` is 4-byte aligned.
        let ptr = unsafe {
            siphon_metal_buffer_contents(self.backing.raw.as_ptr())
                .cast::<f32>()
                .add(self.base_offset as usize / 4)
        };
        // SAFETY: aligned and bounded by `self.len / 4`.
        unsafe { slice::from_raw_parts(ptr, self.len / 4) }
    }

    /// Direct CPU write view as `&mut [f32]`.
    ///
    /// # Panics
    ///
    /// Panics if `self.len()` is not a multiple of 4 or if this buffer wraps a read-only `Mmap`.
    #[must_use]
    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert!(
            self.backing.backing_mmap.is_none()
                && self.base_offset == 0
                && Arc::strong_count(&self.backing) == 1,
            "cannot mutably borrow read-only or shared MetalBuffer"
        );
        assert!(
            self.len.is_multiple_of(4),
            "MetalBuffer length {} not multiple of 4",
            self.len
        );
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: Metal shared buffers are page-aligned and `&mut self` ensures exclusivity.
        let ptr = unsafe { siphon_metal_buffer_contents(self.backing.raw.as_ptr()) };
        // SAFETY: aligned and bounded by `self.len / 4`.
        unsafe { slice::from_raw_parts_mut(ptr.cast::<f32>(), self.len / 4) }
    }

    /// Direct CPU read view as `&[u32]`.
    ///
    /// # Panics
    ///
    /// Panics if `self.len()` or `self.base_offset()` is not a multiple of 4.
    #[must_use]
    pub fn as_u32(&self) -> &[u32] {
        assert!(
            self.len.is_multiple_of(4) && self.base_offset.is_multiple_of(4),
            "MetalBuffer length {} / offset {} not multiple of 4",
            self.len,
            self.base_offset
        );
        if self.len == 0 {
            return &[];
        }
        // SAFETY: Metal shared buffers are page-aligned and `base_offset` is 4-byte aligned.
        let ptr = unsafe {
            siphon_metal_buffer_contents(self.backing.raw.as_ptr())
                .cast::<u32>()
                .add(self.base_offset as usize / 4)
        };
        // SAFETY: aligned and bounded by `self.len / 4`.
        unsafe { slice::from_raw_parts(ptr, self.len / 4) }
    }

    /// Direct CPU read view as `&[u16]` (e.g. raw BF16 bits).
    ///
    /// # Panics
    ///
    /// Panics if `self.len()` or `self.base_offset()` is not a multiple of 2.
    #[must_use]
    pub fn as_u16(&self) -> &[u16] {
        assert!(
            self.len.is_multiple_of(2) && self.base_offset.is_multiple_of(2),
            "MetalBuffer length {} / offset {} not multiple of 2",
            self.len,
            self.base_offset
        );
        if self.len == 0 {
            return &[];
        }
        // SAFETY: Metal shared buffers are page-aligned and `base_offset` is 2-byte aligned.
        let ptr = unsafe {
            siphon_metal_buffer_contents(self.backing.raw.as_ptr())
                .cast::<u16>()
                .add(self.base_offset as usize / 2)
        };
        // SAFETY: aligned and bounded by `self.len / 2`.
        unsafe { slice::from_raw_parts(ptr, self.len / 2) }
    }

    /// Zeroes the entire logical byte range of this buffer.
    pub fn zero(&mut self) {
        self.as_bytes_mut().fill(0);
    }

    fn as_raw(&self) -> *const SiphonMetalBuffer {
        self.backing.raw.as_ptr()
    }
}

struct MappedMetalShard {
    start: usize,
    end: usize,
    buf: MetalBuffer,
}

/// Zero-copy safetensors shard allocator for Apple Silicon Metal.
///
/// Wraps each page-aligned `.safetensors` `Mmap` shard once via `newBufferWithBytesNoCopy`
/// (`MTLResourceHazardTrackingModeUntracked`). Any uploaded weight slice pointing to a
/// 16-byte-aligned offset inside a mapped shard returns a lightweight sub-view with zero
/// `memcpy` and zero extra RAM; unaligned or transformed slices fall back to an untracked
/// read-only `MTLBuffer`.
pub struct MetalShardAllocator<'a> {
    dev: &'a MetalDevice,
    shards: Vec<MappedMetalShard>,
    nocopy_bytes: std::cell::Cell<usize>,
    copied_bytes: std::cell::Cell<usize>,
}

impl<'a> MetalShardAllocator<'a> {
    /// Wraps every safetensors shard in `index` for zero-copy Metal weight loading.
    #[must_use]
    pub fn new(dev: &'a MetalDevice, index: &crate::weight_loader::ShardIndex) -> Self {
        let mut shards = Vec::new();
        if let Some(ckpt) = index.local_checkpoint() {
            for mmap in ckpt.shard_mmaps() {
                if let Ok(buf) = dev.buffer_from_mmap_nocopy(Arc::clone(mmap)) {
                    let start = mmap.as_ptr() as usize;
                    let end = start.saturating_add(mmap.len());
                    shards.push(MappedMetalShard { start, end, buf });
                }
            }
        }
        Self {
            dev,
            shards,
            nocopy_bytes: std::cell::Cell::new(0),
            copied_bytes: std::cell::Cell::new(0),
        }
    }

    /// Total weight bytes satisfied via zero-copy `mmap` sub-views.
    #[must_use]
    pub fn nocopy_bytes(&self) -> usize {
        self.nocopy_bytes.get()
    }

    /// Total weight bytes copied into untracked read-only `MTLBuffer`s.
    #[must_use]
    pub fn copied_bytes(&self) -> usize {
        self.copied_bytes.get()
    }
}

impl crate::weight_loader::DeviceAllocator for MetalShardAllocator<'_> {
    type Buf = MetalBuffer;

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        if len > 0 {
            for shard in &self.shards {
                if ptr >= shard.start && ptr.checked_add(len).is_some_and(|e| e <= shard.end) {
                    let offset = (ptr - shard.start) as u64;
                    if offset.is_multiple_of(16) {
                        self.nocopy_bytes.set(self.nocopy_bytes.get() + len);
                        return shard.buf.slice_readonly(offset, len);
                    }
                    break;
                }
            }
        }
        self.copied_bytes.set(self.copied_bytes.get() + len);
        self.dev.buffer_from_bytes_readonly(bytes)
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.dev.alloc_buffer(bytes)
    }
}

/// Active Metal command buffer with a single compute encoder (serial or concurrent).
pub struct MetalCmdEncoder {
    raw: Option<NonNull<SiphonMetalCmd>>,
    is_concurrent: bool,
}

impl Drop for MetalCmdEncoder {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            let mut err = [0 as c_char; 64];
            // SAFETY: commit & clean up if dropped without explicit `commit_and_wait`.
            let _ = unsafe {
                siphon_metal_cmd_commit_and_wait(raw.as_ptr(), err.as_mut_ptr(), err.len())
            };
        }
    }
}

impl MetalCmdEncoder {
    /// Encodes a compute dispatch with `(buffer, byte_offset)` bindings at indices `0..buffers.len()`
    /// and an optional inline `Copy` parameter struct at `buffer(buffers.len())`.
    ///
    /// # Panics
    ///
    /// Panics if more than 24 buffers are bound or if the command buffer was already committed.
    pub fn dispatch<P: Copy>(
        &mut self,
        pso: &MetalPipeline,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        buffers: &[(&MetalBuffer, u64)],
        params: Option<&P>,
    ) {
        assert!(buffers.len() <= 24, "too many Metal buffer bindings");
        let raw = self.raw.expect("command buffer already committed");
        let mut ptrs = [std::ptr::null::<SiphonMetalBuffer>(); 24];
        let mut offs = [0u64; 24];
        for (i, &(buf, off)) in buffers.iter().enumerate() {
            ptrs[i] = buf.as_raw();
            offs[i] = buf.base_offset + off;
        }
        let (push_ptr, push_len) = match params {
            Some(p) => (
                std::ptr::from_ref(p).cast::<c_void>(),
                u32::try_from(std::mem::size_of::<P>()).expect("params size fits in u32"),
            ),
            None => (std::ptr::null(), 0),
        };
        #[expect(clippy::cast_possible_truncation, reason = "buffers.len() <= 24")]
        let num_bufs = buffers.len() as u32;
        // SAFETY: all pointers remain valid for the duration of `setBuffer`/`setBytes` encoding.
        unsafe {
            siphon_metal_cmd_dispatch(
                raw.as_ptr(),
                pso.raw.as_ptr(),
                grid.0,
                grid.1,
                grid.2,
                tg.0,
                tg.1,
                tg.2,
                ptrs.as_ptr(),
                offs.as_ptr(),
                num_bufs,
                push_ptr,
                push_len,
                num_bufs,
            );
        }
    }

    /// Inserts a `MTLBarrierScopeBuffers` memory barrier in a concurrent compute encoder.
    /// No-op on serial encoders.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer was already committed.
    pub fn memory_barrier(&mut self) {
        if !self.is_concurrent {
            return;
        }
        let raw = self.raw.expect("command buffer already committed");
        // SAFETY: `raw` is a live `SiphonMetalCmd` handle.
        unsafe { siphon_metal_cmd_memory_barrier(raw.as_ptr()) };
    }

    /// Encodes a GPU buffer-to-buffer blit copy (`size` bytes) inside the active command buffer.
    ///
    /// # Panics
    ///
    /// Panics if the command buffer was already committed or if the copy range exceeds either buffer.
    pub fn copy_buffer(
        &mut self,
        src: &MetalBuffer,
        src_offset: u64,
        dst: &MetalBuffer,
        dst_offset: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        let raw = self.raw.expect("command buffer already committed");
        assert!(
            src_offset
                .checked_add(size)
                .is_some_and(|end| end <= src.len() as u64),
            "Metal blit source range {src_offset}..+{size} exceeds src len {}",
            src.len()
        );
        assert!(
            dst_offset
                .checked_add(size)
                .is_some_and(|end| end <= dst.len() as u64),
            "Metal blit dest range {dst_offset}..+{size} exceeds dst len {}",
            dst.len()
        );
        // SAFETY: `raw`, `src`, and `dst` are valid live Metal handles and bounds were checked above.
        unsafe {
            siphon_metal_cmd_copy_buffer(
                raw.as_ptr(),
                src.as_raw(),
                src.base_offset + src_offset,
                dst.as_raw(),
                dst.base_offset + dst_offset,
                size,
            );
        }
    }

    /// Ends encoding and submits the command buffer to the Apple GPU without blocking the host.
    ///
    /// Call [`MetalDevice::wait_async`] (or begin a new command buffer) before reading GPU outputs.
    pub fn commit_async(mut self) -> Result<()> {
        let raw = self.raw.take().expect("command buffer already committed");
        let mut err = [0 as c_char; 512];
        // SAFETY: consumes `raw` exactly once.
        let rc =
            unsafe { siphon_metal_cmd_commit_async(raw.as_ptr(), err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            bail!("Metal async GPU commit failed: {}", decode_err(&err));
        }
        Ok(())
    }

    /// Ends encoding, submits the command buffer to the Apple GPU, and blocks until completion.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU execution fails.
    pub fn commit_and_wait(mut self) -> Result<()> {
        let raw = self.raw.take().expect("command buffer already committed");
        let mut err = [0 as c_char; 512];
        // SAFETY: consumes `raw` exactly once.
        let rc =
            unsafe { siphon_metal_cmd_commit_and_wait(raw.as_ptr(), err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            bail!("Metal GPU command buffer failed: {}", decode_err(&err));
        }
        Ok(())
    }

    /// Ends encoding, submits the current command buffer, and blocks until completion without
    /// consuming `self` (must be followed by [`Self::reopen_concurrent`] before encoding again).
    pub fn commit_in_place(&mut self) -> Result<()> {
        if let Some(raw) = self.raw.take() {
            let mut err = [0 as c_char; 512];
            // SAFETY: consumes `raw` exactly once.
            let rc = unsafe {
                siphon_metal_cmd_commit_and_wait(raw.as_ptr(), err.as_mut_ptr(), err.len())
            };
            if rc != 0 {
                bail!("Metal GPU command buffer failed: {}", decode_err(&err));
            }
        }
        Ok(())
    }

    /// Reopens a fresh concurrent command buffer in place after [`Self::commit_in_place`].
    pub fn reopen_concurrent(&mut self, dev: &MetalDevice) -> Result<()> {
        *self = dev.begin_cmd_concurrent()?;
        Ok(())
    }

    /// Ends encoding, submits the command buffer, waits for completion, and returns hardware
    /// Metal GPU execution time (`GPUEndTime - GPUStartTime`) in seconds.
    ///
    /// # Errors
    ///
    /// Returns an error if GPU execution fails.
    pub fn commit_and_wait_gpu_secs(mut self) -> Result<f64> {
        let raw = self.raw.take().expect("command buffer already committed");
        let mut err = [0 as c_char; 512];
        let mut gpu_secs = 0.0f64;
        // SAFETY: consumes `raw` exactly once and writes to valid `gpu_secs` pointer.
        let rc = unsafe {
            siphon_metal_cmd_commit_and_wait_timed(
                raw.as_ptr(),
                &raw mut gpu_secs,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            bail!("Metal GPU command buffer failed: {}", decode_err(&err));
        }
        Ok(gpu_secs)
    }
}
