//! Live Apple Silicon Metal Tile-Schedule DSL kernel benchmarks via `siphon-metal`'s
//! runtime `[MTLDevice newLibraryWithSource:options:error:]` FFI:
//!
//! 1. NVFP4 (`E2M1 + E4M3/16`) Decode GEMV (`4096 x 4096` and `4096 x 14336`):
//!    scalar baseline vs vectorized `uchar4`/`half4` LUT unpack + `simd_sum`, with CPU f32 parity.
//! 2. Fused `SwiGlu` (`gate + up + silu * up`) NVFP4 GEMV vs unfused 3-kernel baseline.
//! 3. Fused `Add + RmsNorm1p` vs unfused 2-kernel baseline (`rows=1` decode & `rows=256` batch).
//! 4. Tiled `simdgroup_float8x8` MMA GEMM (`M=16, N=4096, K=2048` batched/verify),
//!    verifying CPU f32 numerical parity and achieved TFLOP/s + GB/s.

#[cfg(not(target_os = "macos"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("bench_dsl_metal requires macOS / Apple Silicon Metal");
}

#[cfg(target_os = "macos")]
mod macos_bench {
    use std::{
        ffi::{CStr, CString, c_char, c_int, c_void},
        ptr::NonNull,
    };

    use anyhow::{anyhow, bail, ensure};
    use half::f16;
    use siphon_metal::MetalGraphBackend;

    const ERR_BUF_CAP: usize = 4096;

    // Directly link the Objective-C ARC Metal bridge symbols already compiled by `siphon-metal`.
    unsafe extern "C" {
        fn siphon_metal_create_default_device() -> *mut c_void;
        fn siphon_metal_release(handle: *mut c_void);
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
        fn siphon_metal_cmd_commit_wait(
            cmd: *mut c_void,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> f64;
        fn siphon_metal_cmd_abort(cmd: *mut c_void);
        fn siphon_metal_device_info(device: *mut c_void, out_info: *mut RawDeviceInfo) -> c_int;
    }

    #[repr(C)]
    struct RawDeviceInfo {
        name: [c_char; 256],
        max_buffer_length: u64,
        recommended_max_working_set_size: u64,
        has_unified_memory: u32,
        max_threads_per_threadgroup: u32,
    }

    fn c_str_buf(buf: &[c_char]) -> String {
        // SAFETY: `buf` is NUL-terminated by the Objective-C bridge.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    struct RawHandle(NonNull<c_void>);

    impl RawHandle {
        fn new(ptr: *mut c_void, what: &str) -> anyhow::Result<Self> {
            NonNull::new(ptr)
                .map(Self)
                .ok_or_else(|| anyhow!("Metal FFI returned null for {what}"))
        }

        const fn as_ptr(&self) -> *mut c_void {
            self.0.as_ptr()
        }
    }

    impl Drop for RawHandle {
        fn drop(&mut self) {
            // SAFETY: Retained Metal object released once on drop.
            unsafe { siphon_metal_release(self.0.as_ptr()) };
        }
    }

    struct SharedBuf {
        handle: RawHandle,
        contents: NonNull<u8>,
        byte_len: usize,
    }

    impl SharedBuf {
        fn alloc(device: &RawHandle, bytes: usize) -> anyhow::Result<Self> {
            // SAFETY: `device` is a valid retained `MTLDevice`.
            let ptr = unsafe { siphon_metal_new_buffer(device.as_ptr(), bytes) };
            let handle = RawHandle::new(ptr, "MTLBuffer")?;
            // SAFETY: `handle` is a valid shared `MTLBuffer`.
            let contents = unsafe { siphon_metal_buffer_contents(handle.as_ptr()) }.cast::<u8>();
            let contents = NonNull::new(contents)
                .ok_or_else(|| anyhow!("MTLBuffer.contents returned null"))?;
            Ok(Self {
                handle,
                contents,
                byte_len: bytes,
            })
        }

        fn write<T: Copy>(&mut self, data: &[T]) -> anyhow::Result<()> {
            let nbytes = std::mem::size_of_val(data);
            ensure!(
                nbytes <= self.byte_len,
                "buffer write overflow ({nbytes} > {})",
                self.byte_len
            );
            if nbytes > 0 {
                // SAFETY: Non-overlapping copy within allocated buffer capacity.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().cast::<u8>(),
                        self.contents.as_ptr(),
                        nbytes,
                    );
                }
            }
            Ok(())
        }

        fn read_f32(&self, len: usize) -> anyhow::Result<Vec<f32>> {
            let nbytes = len * 4;
            ensure!(
                nbytes <= self.byte_len,
                "buffer read overflow ({nbytes} > {})",
                self.byte_len
            );
            let mut out = vec![0.0_f32; len];
            if nbytes > 0 {
                // SAFETY: Non-overlapping copy within allocated buffer capacity.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.contents.as_ptr(),
                        out.as_mut_ptr().cast::<u8>(),
                        nbytes,
                    );
                }
            }
            Ok(out)
        }

        const fn raw(&self) -> *mut c_void {
            self.handle.as_ptr()
        }
    }

    struct CmdBatch(Option<NonNull<c_void>>);

    impl CmdBatch {
        fn begin(queue: &RawHandle) -> anyhow::Result<Self> {
            // SAFETY: `queue` is a valid retained `MTLCommandQueue`.
            let ptr = unsafe { siphon_metal_cmd_begin(queue.as_ptr()) };
            let raw = NonNull::new(ptr).ok_or_else(|| anyhow!("failed to begin command batch"))?;
            Ok(Self(Some(raw)))
        }

        fn dispatch<P: Copy>(
            &mut self,
            pipeline: &RawHandle,
            bufs: &[*mut c_void],
            params: &P,
            grid: (u32, u32, u32),
            tg: (u32, u32, u32),
        ) -> anyhow::Result<()> {
            let cmd = self
                .0
                .ok_or_else(|| anyhow!("command batch already committed"))?;
            let offsets = vec![0usize; bufs.len()];
            let num_bufs = u32::try_from(bufs.len())?;
            // SAFETY: Handles are valid for the lifetime of this batch and `params` is copied synchronously.
            unsafe {
                siphon_metal_cmd_dispatch(
                    cmd.as_ptr(),
                    pipeline.as_ptr(),
                    bufs.as_ptr(),
                    offsets.as_ptr(),
                    num_bufs,
                    std::ptr::from_ref(params).cast::<c_void>(),
                    std::mem::size_of::<P>(),
                    grid.0.max(1),
                    grid.1.max(1),
                    grid.2.max(1),
                    tg.0.max(1),
                    tg.1.max(1),
                    tg.2.max(1),
                );
            }
            Ok(())
        }

        fn barrier(&mut self) -> anyhow::Result<()> {
            let cmd = self
                .0
                .ok_or_else(|| anyhow!("command batch already committed"))?;
            // SAFETY: Active compute command encoder.
            unsafe { siphon_metal_cmd_barrier(cmd.as_ptr()) };
            Ok(())
        }

        fn commit_and_wait(mut self) -> anyhow::Result<f64> {
            let cmd = self
                .0
                .take()
                .ok_or_else(|| anyhow!("command batch already committed"))?;
            let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
            // SAFETY: Consumes `cmd` and populates `err_buf` on failure.
            let secs = unsafe {
                siphon_metal_cmd_commit_wait(cmd.as_ptr(), err_buf.as_mut_ptr(), ERR_BUF_CAP)
            };
            if secs < 0.0 {
                bail!("Metal execution failed: {}", c_str_buf(&err_buf));
            }
            Ok(secs)
        }
    }

    impl Drop for CmdBatch {
        fn drop(&mut self) {
            if let Some(cmd) = self.0.take() {
                // SAFETY: Cleanly aborts an uncommitted command batch.
                unsafe { siphon_metal_cmd_abort(cmd.as_ptr()) };
            }
        }
    }

    struct MetalCtx {
        device: RawHandle,
        queue: RawHandle,
        lib: RawHandle,
        device_name: String,
        working_set_gib: f64,
        max_tg: u32,
    }

    impl MetalCtx {
        fn new(msl_src: &str) -> anyhow::Result<Self> {
            // Touch `MetalGraphBackend` type so `siphon-metal` is always linked.
            let _ = std::any::type_name::<MetalGraphBackend>();

            // SAFETY: FFI entry point returning retained `MTLDevice`.
            let dev_ptr = unsafe { siphon_metal_create_default_device() };
            let device = RawHandle::new(dev_ptr, "MTLDevice")?;

            let mut info = RawDeviceInfo {
                name: [0; 256],
                max_buffer_length: 0,
                recommended_max_working_set_size: 0,
                has_unified_memory: 0,
                max_threads_per_threadgroup: 0,
            };
            // SAFETY: Valid device and writable `info`.
            let rc = unsafe { siphon_metal_device_info(device.as_ptr(), &raw mut info) };
            ensure!(rc == 0, "siphon_metal_device_info failed");
            let device_name = c_str_buf(&info.name);
            let working_set_gib =
                info.recommended_max_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0);

            // SAFETY: Valid device.
            let q_ptr = unsafe { siphon_metal_new_command_queue(device.as_ptr()) };
            let queue = RawHandle::new(q_ptr, "MTLCommandQueue")?;

            let c_src = CString::new(msl_src)?;
            let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
            // SAFETY: Valid device, NUL-terminated MSL source, and error buffer.
            let lib_ptr = unsafe {
                siphon_metal_compile_library(
                    device.as_ptr(),
                    c_src.as_ptr(),
                    err_buf.as_mut_ptr(),
                    ERR_BUF_CAP,
                )
            };
            let Some(lib_nn) = NonNull::new(lib_ptr) else {
                bail!("MSL runtime compilation failed:\n{}", c_str_buf(&err_buf));
            };
            let lib = RawHandle(lib_nn);

            Ok(Self {
                device,
                queue,
                lib,
                device_name,
                working_set_gib,
                max_tg: info.max_threads_per_threadgroup,
            })
        }

        fn pipeline(&self, fn_name: &str) -> anyhow::Result<RawHandle> {
            let c_name = CString::new(fn_name)?;
            let mut err_buf = vec![0 as c_char; ERR_BUF_CAP];
            // SAFETY: Valid device and library handles.
            let ptr = unsafe {
                siphon_metal_new_pipeline(
                    self.device.as_ptr(),
                    self.lib.as_ptr(),
                    c_name.as_ptr(),
                    err_buf.as_mut_ptr(),
                    ERR_BUF_CAP,
                )
            };
            let Some(nn) = NonNull::new(ptr) else {
                bail!("pipeline '{fn_name}' failed: {}", c_str_buf(&err_buf));
            };
            Ok(RawHandle(nn))
        }
    }

    // -------------------------------------------------------------------------
    // Metal Shading Language 3.x Tile-Schedule DSL Kernels
    // -------------------------------------------------------------------------

    const DSL_MSL_SOURCE: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant half kE2m1Lut[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// Fast branchless bit-manipulation FP8 E4M3 -> FP16/FP32 conversion (no slow ldexp).
// Valid for all normal finite E4M3 values (exp in 1..14, bias 7 -> f16 bias 15: exp + 8).
static inline half decode_e4m3_fast_half(uchar b) {
    uint sign = uint(b & 0x80u) << 8u;
    uint exp  = (uint(b) >> 3u) & 0xFu;
    uint man  = uint(b) & 0x7u;
    if (exp == 0u) {
        // Subnormal: man * 2^-9 -> exact in f16 (min normal is 2^-14).
        half v = half(man) * half(0.001953125h);
        return (b & 0x80u) ? -v : v;
    }
    ushort hbits = ushort(sign | ((exp + 8u) << 10u) | (man << 7u));
    return as_type<half>(hbits);
}

struct Nvfp4GemvParams {
    uint M;
    uint K;
    uint rows_per_simd;
    uint _pad;
};

struct ElemParams {
    uint n;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct RmsNormParams {
    uint rows;
    uint cols;
    float eps;
    uint one_plus_weight;
};

struct MmaGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

// 1a. Baseline scalar NVFP4 decode GEMV (1 byte at a time, float scalar FMA).
kernel void dsl_nvfp4_gemv_scalar(
    device const uchar *weight [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Nvfp4GemvParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint row = tgid.x * 8u + sg;
    if (row >= p.M) return;
    uint groups16 = p.K >> 4u;
    device const uchar *w_row = weight + size_t(row) * (p.K >> 1u);
    device const uchar *s_row = scales + size_t(row) * groups16;
    float acc = 0.0f;
    for (uint g = lane; g < groups16; g += 32u) {
        float sc = float(decode_e4m3_fast_half(s_row[g]));
        float d = 0.0f;
        uint w_off = g * 8u;
        uint x_off = g * 16u;
        for (uint j = 0u; j < 8u; ++j) {
            uchar b = w_row[w_off + j];
            d = fma(float(kE2m1Lut[b & 0xFu]), x[x_off + j * 2u], d);
            d = fma(float(kE2m1Lut[b >> 4u]),  x[x_off + j * 2u + 1u], d);
        }
        acc = fma(d, sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[row] = acc;
}

// Helper: vectorized uchar4 -> two half4 LUT unpack & dot with half4 x.
static inline half4 unpack_lo_half4(uchar4 w) {
    return half4(kE2m1Lut[w.x & 0xFu], kE2m1Lut[w.x >> 4u],
                 kE2m1Lut[w.y & 0xFu], kE2m1Lut[w.y >> 4u]);
}

static inline half4 unpack_hi_half4(uchar4 w) {
    return half4(kE2m1Lut[w.z & 0xFu], kE2m1Lut[w.z >> 4u],
                 kE2m1Lut[w.w & 0xFu], kE2m1Lut[w.w >> 4u]);
}

static inline half dot16_uchar4x2_half4x4(
    uchar4 w0, uchar4 w1, half4 x0, half4 x1, half4 x2, half4 x3
) {
    half4 a = unpack_lo_half4(w0) * x0;
    a = fma(unpack_hi_half4(w0), x1, a);
    a = fma(unpack_lo_half4(w1), x2, a);
    a = fma(unpack_hi_half4(w1), x3, a);
    return (a.x + a.y) + (a.z + a.w);
}

// 1b. Tile-Schedule DSL vectorized NVFP4 GEMV:
//     Threadgroup (32, 8, 1) = 8 simdgroups x 2 rows/simd = 16 rows/TG,
//     128-bit weight loads (uint4 = 2 x 16-elem groups), uchar2 scale loads, half4 LUT unpack + simd_sum.
kernel void dsl_nvfp4_gemv_vec(
    device const uint4  *weight_u4 [[buffer(0)]],
    device const uchar2 *scales_u2 [[buffer(1)]],
    device const half4  *x_h4 [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Nvfp4GemvParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint row0 = (tgid.x * 8u + sg) * 2u;
    if (row0 >= p.M) return;
    bool has1 = (row0 + 1u) < p.M;

    uint groups32 = p.K >> 5u;
    device const uint4  *w0_row = weight_u4 + size_t(row0) * groups32;
    device const uchar2 *s0_row = scales_u2 + size_t(row0) * groups32;
    device const uint4  *w1_row = has1 ? (w0_row + groups32) : w0_row;
    device const uchar2 *s1_row = has1 ? (s0_row + groups32) : s0_row;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g = lane; g < groups32; g += 32u) {
        // Load 32 half inputs (8 x half4) once and reuse across both rows.
        uint xb = g * 8u;
        half4 x0 = x_h4[xb + 0u];
        half4 x1 = x_h4[xb + 1u];
        half4 x2 = x_h4[xb + 2u];
        half4 x3 = x_h4[xb + 3u];
        half4 x4 = x_h4[xb + 4u];
        half4 x5 = x_h4[xb + 5u];
        half4 x6 = x_h4[xb + 6u];
        half4 x7 = x_h4[xb + 7u];

        uint4 p0 = w0_row[g];
        uchar2 sc0 = s0_row[g];
        half d0_lo = dot16_uchar4x2_half4x4(as_type<uchar4>(p0.x), as_type<uchar4>(p0.y), x0, x1, x2, x3);
        half d0_hi = dot16_uchar4x2_half4x4(as_type<uchar4>(p0.z), as_type<uchar4>(p0.w), x4, x5, x6, x7);
        acc0 = fma(float(d0_lo), float(decode_e4m3_fast_half(sc0.x)),
                   fma(float(d0_hi), float(decode_e4m3_fast_half(sc0.y)), acc0));

        if (has1) {
            uint4 p1 = w1_row[g];
            uchar2 sc1 = s1_row[g];
            half d1_lo = dot16_uchar4x2_half4x4(as_type<uchar4>(p1.x), as_type<uchar4>(p1.y), x0, x1, x2, x3);
            half d1_hi = dot16_uchar4x2_half4x4(as_type<uchar4>(p1.z), as_type<uchar4>(p1.w), x4, x5, x6, x7);
            acc1 = fma(float(d1_lo), float(decode_e4m3_fast_half(sc1.x)),
                       fma(float(d1_hi), float(decode_e4m3_fast_half(sc1.y)), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        out[row0] = acc0;
        if (has1) out[row0 + 1u] = acc1;
    }
}

// 2a. Unfused SiLU * up elementwise kernel.
kernel void dsl_silu_mul_f32(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// 2b. Fused SwiGLU NVFP4 kernel: Threadgroup (32, 8, 1) = 8 rows/TG, reads x once for gate+up,
//     applies silu(g) * u in registers with zero intermediate buffers.
kernel void dsl_nvfp4_swiglu_fused(
    device const uint4  *w_gate [[buffer(0)]],
    device const uchar2 *s_gate [[buffer(1)]],
    device const uint4  *w_up [[buffer(2)]],
    device const uchar2 *s_up [[buffer(3)]],
    device const half4  *x_h4 [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Nvfp4GemvParams &p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint lane = tid.x;
    uint sg = tid.y;
    uint row = tgid.x * 8u + sg;
    if (row >= p.M) return;

    uint groups32 = p.K >> 5u;
    device const uint4  *wg_row = w_gate + size_t(row) * groups32;
    device const uchar2 *sg_row = s_gate + size_t(row) * groups32;
    device const uint4  *wu_row = w_up + size_t(row) * groups32;
    device const uchar2 *su_row = s_up + size_t(row) * groups32;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = lane; g < groups32; g += 32u) {
        uint xb = g * 8u;
        half4 x0 = x_h4[xb + 0u];
        half4 x1 = x_h4[xb + 1u];
        half4 x2 = x_h4[xb + 2u];
        half4 x3 = x_h4[xb + 3u];
        half4 x4 = x_h4[xb + 4u];
        half4 x5 = x_h4[xb + 5u];
        half4 x6 = x_h4[xb + 6u];
        half4 x7 = x_h4[xb + 7u];

        uint4 pg = wg_row[g];
        uchar2 scg = sg_row[g];
        half dg_lo = dot16_uchar4x2_half4x4(as_type<uchar4>(pg.x), as_type<uchar4>(pg.y), x0, x1, x2, x3);
        half dg_hi = dot16_uchar4x2_half4x4(as_type<uchar4>(pg.z), as_type<uchar4>(pg.w), x4, x5, x6, x7);
        acc_g = fma(float(dg_lo), float(decode_e4m3_fast_half(scg.x)),
                    fma(float(dg_hi), float(decode_e4m3_fast_half(scg.y)), acc_g));

        uint4 pu = wu_row[g];
        uchar2 scu = su_row[g];
        half du_lo = dot16_uchar4x2_half4x4(as_type<uchar4>(pu.x), as_type<uchar4>(pu.y), x0, x1, x2, x3);
        half du_hi = dot16_uchar4x2_half4x4(as_type<uchar4>(pu.z), as_type<uchar4>(pu.w), x4, x5, x6, x7);
        acc_u = fma(float(du_lo), float(decode_e4m3_fast_half(scu.x)),
                    fma(float(du_hi), float(decode_e4m3_fast_half(scu.y)), acc_u));
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        out[row] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

// 3a. Unfused residual add (float4 vectorized).
kernel void dsl_add_f32(
    device const float4 *a [[buffer(0)]],
    device const float4 *b [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint vec_n = p.n >> 2u;
    if (gid < vec_n) {
        out[gid] = a[gid] + b[gid];
    }
}

// 3b. Unfused RMSNorm1p (float4 vectorized).
kernel void dsl_rmsnorm1p_f32(
    device const float4 *x [[buffer(0)]],
    device const float4 *w [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint vec_cols = p.cols >> 2u;
    device const float4 *x_row = x + size_t(row) * vec_cols;
    device float4 *o_row = out + size_t(row) * vec_cols;

    float4 acc = float4(0.0f);
    for (uint i = tid; i < vec_cols; i += 256u) {
        float4 v = x_row[i];
        acc += v * v;
    }
    float sq = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_buf[0];
    float4 bias = float4(p.one_plus_weight != 0u ? 1.0f : 0.0f);
    for (uint i = tid; i < vec_cols; i += 256u) {
        o_row[i] = x_row[i] * inv_rms * (bias + w[i]);
    }
}

// 3c. Fused Add + RMSNorm1p (single pass, eliminates intermediate write+read & barrier).
kernel void dsl_fused_add_rmsnorm1p_f32(
    device const float4 *lhs [[buffer(0)]],
    device const float4 *rhs [[buffer(1)]],
    device const float4 *w [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    constant RmsNormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint vec_cols = p.cols >> 2u;
    device const float4 *a_row = lhs + size_t(row) * vec_cols;
    device const float4 *b_row = rhs + size_t(row) * vec_cols;
    device float4 *o_row = out + size_t(row) * vec_cols;

    float4 acc = float4(0.0f);
    for (uint i = tid; i < vec_cols; i += 256u) {
        float4 s = a_row[i] + b_row[i];
        acc += s * s;
    }
    float sq = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    threadgroup float sg_buf[8];
    if (lane == 0u) sg_buf[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_buf[0];
    float4 bias = float4(p.one_plus_weight != 0u ? 1.0f : 0.0f);
    for (uint i = tid; i < vec_cols; i += 256u) {
        float4 s = a_row[i] + b_row[i];
        o_row[i] = s * inv_rms * (bias + w[i]);
    }
}

// 4. Tiled simdgroup_float8x8 MMA GEMM: C[M, N] = A[M, K] * B[N, K]^T
//    Coalesced float4 threadgroup staging + hardware-transposed simdgroup_load(transpose=true).
//    Tile: BM=16, BN=64, BK=32, 4 simdgroups (128 threads), each computes 16x16 (2x2 of 8x8).
kernel void dsl_simdgroup_mma_gemm_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmaGemmParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint kBM = 16u;
    constexpr uint kBN = 64u;
    constexpr uint kBK = 32u;
    constexpr uint kBK4 = kBK >> 2u;  // 8 float4s per row

    threadgroup float4 sA4[kBM * kBK4];
    threadgroup float4 sB4[kBN * kBK4];
    threadgroup const float *sA = (threadgroup const float *)sA4;
    threadgroup const float *sB = (threadgroup const float *)sB4;

    uint bm = tgid.y * kBM;
    uint bn = tgid.x * kBN;
    uint k4_stride = p.K >> 2u;
    device const float4 *A4 = (device const float4 *)A;
    device const float4 *B4 = (device const float4 *)B;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += kBK) {
        uint k0_4 = k0 >> 2u;
        // A tile: 16 * 8 = 128 float4s -> 1 coalesced float4 load per thread.
        {
            uint r = tid >> 3u;
            uint c4 = tid & 7u;
            sA4[tid] = ((bm + r) < p.M) ? A4[size_t(bm + r) * k4_stride + k0_4 + c4] : float4(0.0f);
        }
        // B tile: 64 * 8 = 512 float4s -> 4 coalesced float4 loads per thread (row-major [BN, BK]).
        for (uint it = 0u; it < 4u; ++it) {
            uint idx = tid + it * 128u;
            uint r = idx >> 3u;
            uint c4 = idx & 7u;
            sB4[idx] = ((bn + r) < p.N) ? B4[size_t(bn + r) * k4_stride + k0_4 + c4] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_n = sg * 16u;
        for (uint kk = 0u; kk < kBK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + 0u * kBK + kk, kBK);
            simdgroup_load(a1, sA + 8u * kBK + kk, kBK);
            // Load [8, 8] blocks from sB[sg_n..+16, kk..+8] with hardware transpose -> [k, n].
            simdgroup_load(b0, sB + (sg_n + 0u) * kBK + kk, kBK, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n + 8u) * kBK + kk, kBK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint c_col = bn + sg * 16u;
    if (bm + 8u <= p.M && c_col + 16u <= p.N) {
        simdgroup_store(acc00, C + size_t(bm + 0u) * p.N + c_col + 0u, p.N);
        simdgroup_store(acc01, C + size_t(bm + 0u) * p.N + c_col + 8u, p.N);
        if (bm + 16u <= p.M) {
            simdgroup_store(acc10, C + size_t(bm + 8u) * p.N + c_col + 0u, p.N);
            simdgroup_store(acc11, C + size_t(bm + 8u) * p.N + c_col + 8u, p.N);
        }
    }
}
";

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Nvfp4GemvParams {
        m: u32,
        k: u32,
        rows_per_simd: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ElemParams {
        n: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        rows: u32,
        cols: u32,
        eps: f32,
        one_plus_weight: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MmaGemmParams {
        m: u32,
        n: u32,
        k: u32,
        _pad: u32,
    }

    fn host_decode_e2m1(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[usize::from(nib & 7)];
        if (nib & 8) != 0 { -v } else { v }
    }

    fn host_decode_e4m3(b: u8) -> f32 {
        let sign = (b >> 7) & 1;
        let exp = i32::from((b >> 3) & 0xF);
        let man = f32::from(b & 0x7);
        let v = if exp == 0 {
            man * 2.0_f32.powi(-9)
        } else if exp == 15 && (b & 0x7) == 7 {
            0.0
        } else {
            (1.0 + man * 0.125) * 2.0_f32.powi(exp - 7)
        };
        if sign != 0 { -v } else { v }
    }

    fn make_nvfp4_weights(m: usize, k: usize, seed_offset: usize) -> (Vec<u8>, Vec<u8>) {
        const SAFE_SCALES: [u8; 16] = [
            0x18, 0x1A, 0x1C, 0x1E, 0x20, 0x22, 0x24, 0x26, 0x28, 0x2A, 0x2C, 0x2E, 0x30, 0x32,
            0x34, 0x36,
        ];
        let w_bytes = m * (k / 2);
        let s_bytes = m * (k / 16);
        let w: Vec<u8> = (0..w_bytes)
            .map(|i| {
                let h = (i.wrapping_add(seed_offset).wrapping_mul(2_654_435_761)) ^ (i >> 3);
                (h & 0xFF) as u8
            })
            .collect();
        let s: Vec<u8> = (0..s_bytes)
            .map(|i| {
                let idx = (i
                    .wrapping_add(seed_offset)
                    .wrapping_mul(1_103_515_245)
                    .wrapping_add(12345))
                    & 15;
                SAFE_SCALES[idx]
            })
            .collect();
        (w, s)
    }

    fn make_half_x(k_dim: usize) -> (Vec<u16>, Vec<f32>) {
        let mut x16 = Vec::with_capacity(k_dim);
        let mut x32 = Vec::with_capacity(k_dim);
        for idx in 0..k_dim {
            let bucket = i32::try_from((idx * 17 + 5) % 15).unwrap_or(0) - 7;
            let h = f16::from_f32((bucket as f32) * 0.007_812_5);
            x16.push(h.to_bits());
            x32.push(h.to_f32());
        }
        (x16, x32)
    }

    fn cpu_nvfp4_gemv_rows(
        weights: &[u8],
        scales: &[u8],
        input_x: &[f32],
        m_dim: usize,
        k_dim: usize,
        sample_rows: usize,
    ) -> Vec<f32> {
        let rows = m_dim.min(sample_rows);
        let groups = k_dim / 16;
        let mut out = vec![0.0_f32; rows];
        for (row, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for grp in 0..groups {
                let sc = f64::from(host_decode_e4m3(scales[row * groups + grp]));
                let mut dot_grp = 0.0_f64;
                let w_off = row * (k_dim / 2) + grp * 8;
                for byte_idx in 0..8 {
                    let byte = weights[w_off + byte_idx];
                    dot_grp += f64::from(host_decode_e2m1(byte & 0xF))
                        * f64::from(input_x[grp * 16 + byte_idx * 2]);
                    dot_grp += f64::from(host_decode_e2m1(byte >> 4))
                        * f64::from(input_x[grp * 16 + byte_idx * 2 + 1]);
                }
                acc += dot_grp * sc;
            }
            *slot = acc as f32;
        }
        out
    }

    fn max_abs_err(got: &[f32], expected: &[f32]) -> f32 {
        got.iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }

    fn bench_batched<F>(queue: &RawHandle, iters: usize, mut encode_one: F) -> anyhow::Result<f64>
    where
        F: FnMut(&mut CmdBatch) -> anyhow::Result<()>,
    {
        let mut cmd = CmdBatch::begin(queue)?;
        for _ in 0..iters {
            encode_one(&mut cmd)?;
        }
        let total = cmd.commit_and_wait()?;
        Ok(total / (iters.max(1) as f64))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive 4-kernel Apple Silicon Metal DSL benchmark with CPU parity checks"
    )]
    pub fn run() -> anyhow::Result<()> {
        let ctx = MetalCtx::new(DSL_MSL_SOURCE)?;
        println!("=== Siphon Apple Silicon Metal Tile-Schedule DSL Benchmark ===");
        println!(
            "Device      : {} (unified=true, working_set={:.1} GiB, max_tg={})",
            ctx.device_name, ctx.working_set_gib, ctx.max_tg
        );
        println!();

        let p_nvfp4_scalar = ctx.pipeline("dsl_nvfp4_gemv_scalar")?;
        let p_nvfp4_vec = ctx.pipeline("dsl_nvfp4_gemv_vec")?;
        let p_silu_mul = ctx.pipeline("dsl_silu_mul_f32")?;
        let p_swiglu_fused = ctx.pipeline("dsl_nvfp4_swiglu_fused")?;
        let p_add = ctx.pipeline("dsl_add_f32")?;
        let p_rmsnorm = ctx.pipeline("dsl_rmsnorm1p_f32")?;
        let p_fused_add_rms = ctx.pipeline("dsl_fused_add_rmsnorm1p_f32")?;
        let p_mma_gemm = ctx.pipeline("dsl_simdgroup_mma_gemm_f32")?;

        // ---------------------------------------------------------------------
        // 1. NVFP4 (E2M1 + E4M3/16) Decode GEMV: 4096x4096 and 4096x14336
        // ---------------------------------------------------------------------
        println!("--- 1. NVFP4 (E2M1 + E4M3/16) Decode GEMV ---");
        for (k, m) in [(4096usize, 4096usize), (4096, 14_336)] {
            let (w, s) = make_nvfp4_weights(m, k, 13);
            let (x16, x32) = make_half_x(k);
            let cpu_ref = cpu_nvfp4_gemv_rows(&w, &s, &x32, m, k, 256);

            let mut b_w = SharedBuf::alloc(&ctx.device, w.len())?;
            let mut b_s = SharedBuf::alloc(&ctx.device, s.len())?;
            let mut b_x16 = SharedBuf::alloc(&ctx.device, x16.len() * 2)?;
            let mut b_x32 = SharedBuf::alloc(&ctx.device, x32.len() * 4)?;
            let b_y = SharedBuf::alloc(&ctx.device, m * 4)?;
            b_w.write(&w)?;
            b_s.write(&s)?;
            b_x16.write(&x16)?;
            b_x32.write(&x32)?;

            let params = Nvfp4GemvParams {
                m: u32::try_from(m)?,
                k: u32::try_from(k)?,
                rows_per_simd: 2,
                _pad: 0,
            };

            let grid_scalar = (u32::try_from(m.div_ceil(8))?, 1, 1);
            let grid_vec = (u32::try_from(m.div_ceil(16))?, 1, 1);

            // Warmup GPU clocks + parity
            let _ = bench_batched(&ctx.queue, 40, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_scalar,
                    &[b_w.raw(), b_s.raw(), b_x32.raw(), b_y.raw()],
                    &params,
                    grid_scalar,
                    (32, 8, 1),
                )
            })?;
            let err_scalar = max_abs_err(&b_y.read_f32(cpu_ref.len())?, &cpu_ref);

            let mean_s = bench_batched(&ctx.queue, 80, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_scalar,
                    &[b_w.raw(), b_s.raw(), b_x32.raw(), b_y.raw()],
                    &params,
                    grid_scalar,
                    (32, 8, 1),
                )
            })?;

            let _ = bench_batched(&ctx.queue, 40, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[b_w.raw(), b_s.raw(), b_x16.raw(), b_y.raw()],
                    &params,
                    grid_vec,
                    (32, 8, 1),
                )
            })?;
            let err_vec = max_abs_err(&b_y.read_f32(cpu_ref.len())?, &cpu_ref);
            ensure!(
                err_scalar < 1e-3 && err_vec < 1e-3,
                "NVFP4 GEMV parity failed ({k}x{m}): scalar={err_scalar:.3e}, vec={err_vec:.3e}"
            );

            let mean_v = bench_batched(&ctx.queue, 80, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[b_w.raw(), b_s.raw(), b_x16.raw(), b_y.raw()],
                    &params,
                    grid_vec,
                    (32, 8, 1),
                )
            })?;

            let bytes = (w.len() + s.len() + k * 2 + m * 4) as f64;
            println!(
                "  NVFP4 GEMV ({k:>4} x {m:<5}, {:>5.2} MB): scalar {:>6.2} us ({:>6.1} GB/s, err={err_scalar:.2e}) -> DSL vec {:>6.2} us ({:>6.1} GB/s, err={err_vec:.2e}) | {:.2}x",
                bytes / 1e6,
                mean_s * 1e6,
                (bytes / 1e9) / mean_s,
                mean_v * 1e6,
                (bytes / 1e9) / mean_v,
                mean_s / mean_v,
            );
        }
        println!();

        // ---------------------------------------------------------------------
        // 2. Fused SwiGLU (gate + up + silu*up) vs Unfused 3-Kernel Baseline
        // ---------------------------------------------------------------------
        println!("--- 2. Fused NVFP4 SwiGLU (gate + up + silu*up) vs Unfused 3-Kernel ---");
        {
            let (k, m) = (4096usize, 14_336usize);
            let (wg, sg) = make_nvfp4_weights(m, k, 101);
            let (wu, su) = make_nvfp4_weights(m, k, 211);
            let (x16, x32) = make_half_x(k);

            let ref_g = cpu_nvfp4_gemv_rows(&wg, &sg, &x32, m, k, 256);
            let ref_u = cpu_nvfp4_gemv_rows(&wu, &su, &x32, m, k, 256);
            let cpu_ref: Vec<f32> = ref_g
                .iter()
                .zip(&ref_u)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();

            let mut buf_gate_w = SharedBuf::alloc(&ctx.device, wg.len())?;
            let mut buf_gate_s = SharedBuf::alloc(&ctx.device, sg.len())?;
            let mut buf_up_w = SharedBuf::alloc(&ctx.device, wu.len())?;
            let mut buf_up_s = SharedBuf::alloc(&ctx.device, su.len())?;
            let mut buf_x16 = SharedBuf::alloc(&ctx.device, x16.len() * 2)?;
            let buf_gate_out = SharedBuf::alloc(&ctx.device, m * 4)?;
            let buf_up_out = SharedBuf::alloc(&ctx.device, m * 4)?;
            let buf_out = SharedBuf::alloc(&ctx.device, m * 4)?;
            buf_gate_w.write(&wg)?;
            buf_gate_s.write(&sg)?;
            buf_up_w.write(&wu)?;
            buf_up_s.write(&su)?;
            buf_x16.write(&x16)?;

            let gemv_p = Nvfp4GemvParams {
                m: u32::try_from(m)?,
                k: u32::try_from(k)?,
                rows_per_simd: 2,
                _pad: 0,
            };
            let elem_p = ElemParams {
                n: u32::try_from(m)?,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let grid_vec = (u32::try_from(m.div_ceil(16))?, 1, 1);
            let grid_fused = (u32::try_from(m.div_ceil(8))?, 1, 1);
            let grid_elem = (u32::try_from(m.div_ceil(256))?, 1, 1);

            let _ = bench_batched(&ctx.queue, 5, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[
                        buf_gate_w.raw(),
                        buf_gate_s.raw(),
                        buf_x16.raw(),
                        buf_gate_out.raw(),
                    ],
                    &gemv_p,
                    grid_vec,
                    (32, 8, 1),
                )?;
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[
                        buf_up_w.raw(),
                        buf_up_s.raw(),
                        buf_x16.raw(),
                        buf_up_out.raw(),
                    ],
                    &gemv_p,
                    grid_vec,
                    (32, 8, 1),
                )?;
                cmd.barrier()?;
                cmd.dispatch(
                    &p_silu_mul,
                    &[buf_gate_out.raw(), buf_up_out.raw(), buf_out.raw()],
                    &elem_p,
                    grid_elem,
                    (256, 1, 1),
                )
            })?;
            let err_unfused = max_abs_err(&buf_out.read_f32(cpu_ref.len())?, &cpu_ref);

            let mean_u = bench_batched(&ctx.queue, 40, |cmd| {
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[
                        buf_gate_w.raw(),
                        buf_gate_s.raw(),
                        buf_x16.raw(),
                        buf_gate_out.raw(),
                    ],
                    &gemv_p,
                    grid_vec,
                    (32, 8, 1),
                )?;
                cmd.dispatch(
                    &p_nvfp4_vec,
                    &[
                        buf_up_w.raw(),
                        buf_up_s.raw(),
                        buf_x16.raw(),
                        buf_up_out.raw(),
                    ],
                    &gemv_p,
                    grid_vec,
                    (32, 8, 1),
                )?;
                cmd.barrier()?;
                cmd.dispatch(
                    &p_silu_mul,
                    &[buf_gate_out.raw(), buf_up_out.raw(), buf_out.raw()],
                    &elem_p,
                    grid_elem,
                    (256, 1, 1),
                )
            })?;

            let _ = bench_batched(&ctx.queue, 5, |cmd| {
                cmd.dispatch(
                    &p_swiglu_fused,
                    &[
                        buf_gate_w.raw(),
                        buf_gate_s.raw(),
                        buf_up_w.raw(),
                        buf_up_s.raw(),
                        buf_x16.raw(),
                        buf_out.raw(),
                    ],
                    &gemv_p,
                    grid_fused,
                    (32, 8, 1),
                )
            })?;
            let err_fused = max_abs_err(&buf_out.read_f32(cpu_ref.len())?, &cpu_ref);
            ensure!(
                err_unfused < 1e-3 && err_fused < 1e-3,
                "SwiGLU parity failed: unfused={err_unfused:.3e}, fused={err_fused:.3e}"
            );

            let mean_f = bench_batched(&ctx.queue, 40, |cmd| {
                cmd.dispatch(
                    &p_swiglu_fused,
                    &[
                        buf_gate_w.raw(),
                        buf_gate_s.raw(),
                        buf_up_w.raw(),
                        buf_up_s.raw(),
                        buf_x16.raw(),
                        buf_out.raw(),
                    ],
                    &gemv_p,
                    grid_fused,
                    (32, 8, 1),
                )
            })?;

            let min_bytes = (2 * (wg.len() + sg.len()) + k * 2 + m * 4) as f64;
            println!(
                "  SwiGLU ({k} -> {m}, {:>5.2} MB): unfused 3-kern {:>6.2} us ({:>5.1} GB/s, err={err_unfused:.2e}) -> fused 1-kern {:>6.2} us ({:>5.1} GB/s, err={err_fused:.2e}) | {:.2}x",
                min_bytes / 1e6,
                mean_u * 1e6,
                (min_bytes / 1e9) / mean_u,
                mean_f * 1e6,
                (min_bytes / 1e9) / mean_f,
                mean_u / mean_f,
            );
        }
        println!();

        // ---------------------------------------------------------------------
        // 3. Fused Add + RmsNorm1p vs Unfused 2-Kernel Baseline
        // ---------------------------------------------------------------------
        println!("--- 3. Fused Add + RmsNorm1p vs Unfused 2-Kernel ---");
        for (rows, cols) in [(1usize, 4096usize), (256, 4096)] {
            let numel = rows * cols;
            let eps = 1e-6_f32;
            let lhs: Vec<f32> = (0..numel)
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let rhs: Vec<f32> = (0..numel)
                .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let gamma: Vec<f32> = (0..cols)
                .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.02)
                .collect();

            let mut cpu_ref = vec![0.0_f32; numel];
            for row in 0..rows {
                let mut sq = 0.0_f64;
                for col in 0..cols {
                    let sum = f64::from(lhs[row * cols + col]) + f64::from(rhs[row * cols + col]);
                    sq += sum * sum;
                }
                let inv_rms = 1.0 / (sq / (cols as f64) + f64::from(eps)).sqrt();
                for col in 0..cols {
                    let sum = f64::from(lhs[row * cols + col]) + f64::from(rhs[row * cols + col]);
                    cpu_ref[row * cols + col] =
                        (sum * inv_rms * (1.0 + f64::from(gamma[col]))) as f32;
                }
            }

            let mut buf_lhs = SharedBuf::alloc(&ctx.device, numel * 4)?;
            let mut buf_rhs = SharedBuf::alloc(&ctx.device, numel * 4)?;
            let mut buf_gamma = SharedBuf::alloc(&ctx.device, cols * 4)?;
            let buf_tmp = SharedBuf::alloc(&ctx.device, numel * 4)?;
            let buf_out = SharedBuf::alloc(&ctx.device, numel * 4)?;
            buf_lhs.write(&lhs)?;
            buf_rhs.write(&rhs)?;
            buf_gamma.write(&gamma)?;

            let elem_p = ElemParams {
                n: u32::try_from(numel)?,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let rms_p = RmsNormParams {
                rows: u32::try_from(rows)?,
                cols: u32::try_from(cols)?,
                eps,
                one_plus_weight: 1,
            };
            let grid_add = (u32::try_from((numel / 4).div_ceil(256))?, 1, 1);
            let grid_rms = (u32::try_from(rows)?, 1, 1);

            let _ = bench_batched(&ctx.queue, 5, |cmd| {
                cmd.dispatch(
                    &p_add,
                    &[buf_lhs.raw(), buf_rhs.raw(), buf_tmp.raw()],
                    &elem_p,
                    grid_add,
                    (256, 1, 1),
                )?;
                cmd.barrier()?;
                cmd.dispatch(
                    &p_rmsnorm,
                    &[buf_tmp.raw(), buf_gamma.raw(), buf_out.raw()],
                    &rms_p,
                    grid_rms,
                    (256, 1, 1),
                )
            })?;
            let err_u = max_abs_err(&buf_out.read_f32(numel)?, &cpu_ref);

            let mean_u = bench_batched(&ctx.queue, 100, |cmd| {
                cmd.dispatch(
                    &p_add,
                    &[buf_lhs.raw(), buf_rhs.raw(), buf_tmp.raw()],
                    &elem_p,
                    grid_add,
                    (256, 1, 1),
                )?;
                cmd.barrier()?;
                cmd.dispatch(
                    &p_rmsnorm,
                    &[buf_tmp.raw(), buf_gamma.raw(), buf_out.raw()],
                    &rms_p,
                    grid_rms,
                    (256, 1, 1),
                )
            })?;

            let _ = bench_batched(&ctx.queue, 5, |cmd| {
                cmd.dispatch(
                    &p_fused_add_rms,
                    &[buf_lhs.raw(), buf_rhs.raw(), buf_gamma.raw(), buf_out.raw()],
                    &rms_p,
                    grid_rms,
                    (256, 1, 1),
                )
            })?;
            let err_f = max_abs_err(&buf_out.read_f32(numel)?, &cpu_ref);
            ensure!(
                err_u < 1e-4 && err_f < 1e-4,
                "Add+RmsNorm1p parity failed ({rows}x{cols}): unfused={err_u:.3e}, fused={err_f:.3e}"
            );

            let mean_f = bench_batched(&ctx.queue, 100, |cmd| {
                cmd.dispatch(
                    &p_fused_add_rms,
                    &[buf_lhs.raw(), buf_rhs.raw(), buf_gamma.raw(), buf_out.raw()],
                    &rms_p,
                    grid_rms,
                    (256, 1, 1),
                )
            })?;

            let min_bytes = (3 * numel + cols) * 4;
            println!(
                "  Add+RmsNorm1p ({rows:>3} x {cols}, {:>5.2} MB): unfused {:>6.2} us ({:>5.1} GB/s, err={err_u:.2e}) -> fused {:>6.2} us ({:>5.1} GB/s, err={err_f:.2e}) | {:.2}x",
                (min_bytes as f64) / 1e6,
                mean_u * 1e6,
                ((min_bytes as f64) / 1e9) / mean_u,
                mean_f * 1e6,
                ((min_bytes as f64) / 1e9) / mean_f,
                mean_u / mean_f,
            );
        }
        println!();

        // ---------------------------------------------------------------------
        // 4. Tiled simdgroup_float8x8 MMA GEMM (M=16, N=4096, K=2048)
        // ---------------------------------------------------------------------
        println!("--- 4. Tiled simdgroup_float8x8 MMA GEMM (M=16, N=4096, K=2048) ---");
        {
            let (m_dim, n_dim, k_dim) = (16usize, 4096usize, 2048usize);
            let mat_a: Vec<f32> = (0..m_dim * k_dim)
                .map(|i| (((i * 13 + 3) % 15) as f32 - 7.0) * 0.03125)
                .collect();
            let mat_b: Vec<f32> = (0..n_dim * k_dim)
                .map(|i| (((i * 17 + 5) % 15) as f32 - 7.0) * 0.03125)
                .collect();

            let mut buf_a = SharedBuf::alloc(&ctx.device, mat_a.len() * 4)?;
            let mut buf_b = SharedBuf::alloc(&ctx.device, mat_b.len() * 4)?;
            let buf_c = SharedBuf::alloc(&ctx.device, m_dim * n_dim * 4)?;
            buf_a.write(&mat_a)?;
            buf_b.write(&mat_b)?;

            let params = MmaGemmParams {
                m: u32::try_from(m_dim)?,
                n: u32::try_from(n_dim)?,
                k: u32::try_from(k_dim)?,
                _pad: 0,
            };
            let grid = (u32::try_from(n_dim / 64)?, u32::try_from(m_dim / 16)?, 1);

            let _ = bench_batched(&ctx.queue, 5, |cmd| {
                cmd.dispatch(
                    &p_mma_gemm,
                    &[buf_a.raw(), buf_b.raw(), buf_c.raw()],
                    &params,
                    grid,
                    (128, 1, 1),
                )
            })?;
            let got_c = buf_c.read_f32(m_dim * n_dim)?;

            // CPU f64 reference across all 16 rows x 64 sampled columns.
            let mut err_mma = 0.0_f32;
            for row in 0..m_dim {
                for col in (0..n_dim).step_by(63) {
                    let mut ref_v = 0.0_f64;
                    for kk in 0..k_dim {
                        ref_v +=
                            f64::from(mat_a[row * k_dim + kk]) * f64::from(mat_b[col * k_dim + kk]);
                    }
                    let diff = (got_c[row * n_dim + col] - (ref_v as f32)).abs();
                    err_mma = err_mma.max(diff);
                }
            }
            ensure!(
                err_mma < 1e-3,
                "simdgroup MMA GEMM parity failed: {err_mma:.3e}"
            );

            let mean = bench_batched(&ctx.queue, 40, |cmd| {
                cmd.dispatch(
                    &p_mma_gemm,
                    &[buf_a.raw(), buf_b.raw(), buf_c.raw()],
                    &params,
                    grid,
                    (128, 1, 1),
                )
            })?;

            let flops = 2.0 * (m_dim as f64) * (n_dim as f64) * (k_dim as f64);
            let bytes = ((m_dim * k_dim + n_dim * k_dim + m_dim * n_dim) * 4) as f64;
            let tflops = (flops / 1e12) / mean;
            let gb_s = (bytes / 1e9) / mean;
            println!(
                "  simdgroup_float8x8 MMA ({m_dim} x {n_dim} x {k_dim}, {:>5.2} MB): {:>6.2} us | {:>5.2} TFLOP/s | {:>6.1} GB/s | max_abs_err={err_mma:.2e}",
                bytes / 1e6,
                mean * 1e6,
                tflops,
                gb_s,
            );
        }

        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    macos_bench::run()
}
