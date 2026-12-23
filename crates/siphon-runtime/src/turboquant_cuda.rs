//! NVIDIA CUDA dispatcher, GPU KV buffer, and RTX parity tests for Laminar's canonical
//! **`TurboQuant`** (`PolarQuant`/FWHT + 2/3-bit Gaussian Lloyd-Max + 1-bit `QJL` unbiased
//! inner-product residual) KV cache kernels (`head_dim = 512`).
//!
//! All CUDA device code is emitted by `laminar-core` via [`KernelJitCache::compile_turboquant_cuda_bundle`]
//! (zero handwritten `.cu` files in Siphon) and verified at `0 B` stack frame / `0 B` spills.

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
};
use siphon_kernels::KernelJitCache;

use crate::gpu::{GpuArchCaps, KernelArgs, load_module};
use crate::turboquant::TurboQuantFormat;

/// Fixed head dimension supported by Laminar's register-resident `FWHT-256 x 2` kernels.
pub const TURBOQUANT_CUDA_HEAD_DIM: usize = 512;

#[inline]
const fn lcfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    }
}

/// Loaded CUDA kernels for Laminar's canonical `TurboQuant` KV cache family (`head_dim = 512`).
pub struct CudaTurboQuantKernels {
    _module: Arc<CudaModule>,
    encode_tq2qjl_hd512: CudaFunction,
    encode_tq3_hd512: CudaFunction,
    sparse_attn_tq2qjl_hd512: CudaFunction,
    sparse_attn_tq3_hd512: CudaFunction,
}

impl CudaTurboQuantKernels {
    /// Emits and compiles (or fetches from the content-addressed disk cache) Laminar's canonical
    /// `TurboQuant` CUDA bundle on `ctx`.
    pub fn compile_and_load(ctx: &Arc<CudaContext>, arch_caps: &GpuArchCaps) -> Result<Self> {
        let target = arch_caps.to_engine_target();
        let cache = KernelJitCache::default_root();
        let artifact = cache
            .compile_turboquant_cuda_bundle(&target)
            .context("compiling canonical TurboQuant CUDA bundle")?;
        let cubin = std::fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading compiled TurboQuant cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(ctx, "laminar_turboquant", &cubin)?;
        let req = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading TurboQuant CUDA kernel `{name}`"))
        };
        Ok(Self {
            encode_tq2qjl_hd512: req("laminar_turboquant_encode_tq2qjl_hd512_bf16")?,
            encode_tq3_hd512: req("laminar_turboquant_encode_tq3_hd512_bf16")?,
            sparse_attn_tq2qjl_hd512: req("laminar_turboquant_sparse_attn_tq2qjl_hd512_bf16")?,
            sparse_attn_tq3_hd512: req("laminar_turboquant_sparse_attn_tq3_hd512_bf16")?,
            _module: module,
        })
    }

    /// Encodes `n_toks` BF16 KV vectors (`[n_toks, 512]`) into split SoA `TurboQuant` device
    /// buffers (`dst_codes`, optional `dst_qjl`, and `dst_norms` of `[n_toks, 2]` `__half2`).
    ///
    /// Pass `dst_qjl_ptr = 0` for [`TurboQuantFormat::Tq3`].
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit CUDA launcher with typed device pointers and format"
    )]
    pub fn launch_encode_hd512(
        &self,
        stream: &Arc<CudaStream>,
        fmt: TurboQuantFormat,
        src_bf16_ptr: u64,
        dst_codes_ptr: u64,
        dst_qjl_ptr: u64,
        dst_norms_ptr: u64,
        n_toks: usize,
    ) -> Result<()> {
        if n_toks == 0 {
            return Ok(());
        }
        let qjl_ptr = if fmt.has_qjl() {
            ensure!(
                dst_qjl_ptr != 0,
                "TurboQuant format {fmt:?} requires non-null dst_qjl_ptr"
            );
            dst_qjl_ptr
        } else {
            0
        };
        let func = match fmt {
            TurboQuantFormat::Tq2Qjl => &self.encode_tq2qjl_hd512,
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => &self.encode_tq3_hd512,
        };
        let mut a = KernelArgs::default();
        a.u64(src_bf16_ptr)
            .u64(dst_codes_ptr)
            .u64(qjl_ptr)
            .u64(dst_norms_ptr)
            .i32(i32::try_from(n_toks).context("n_toks exceeds i32")?);
        // SAFETY: exact ABI match for `laminar_turboquant_encode_{tq2qjl,tq3}_hd512_bf16`.
        // 2 warps (64 threads) per token cover the two 256-dim FWHT halves in registers.
        unsafe {
            a.launch(
                stream,
                func,
                lcfg((u32::try_from(n_toks)?, 1, 1), (64, 1, 1)),
            )?;
        }
        Ok(())
    }

    /// Executes single-query multi-head `TurboQuant` attention directly in rotated space
    /// (`q_all: [n_heads, 512]` BF16 -> `out_all: [n_heads, 512]` BF16) using 4-warp split-KV
    /// reduction.
    ///
    /// - Pass `row_indices_ptr = 0` for dense `0..kv_len`, or a device `const int32_t[kv_len]`
    ///   array for zero-gather sparse attention (entries `< 0` are skipped as `-1` sentinels).
    /// - Pass `attn_sink_ptr = 0` for standard softmax, or a device `const float[n_heads]`
    ///   attention-sink logit vector (as used by DeepSeek-V4.1).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit CUDA sparse attention launcher with typed device pointers"
    )]
    pub fn launch_sparse_attn_hd512(
        &self,
        stream: &Arc<CudaStream>,
        fmt: TurboQuantFormat,
        q_bf16_ptr: u64,
        kv_codes_ptr: u64,
        kv_qjl_ptr: u64,
        kv_norms_ptr: u64,
        row_indices_ptr: u64,
        attn_sink_ptr: u64,
        out_bf16_ptr: u64,
        n_heads: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<()> {
        if n_heads == 0 {
            return Ok(());
        }
        let qjl_ptr = if fmt.has_qjl() {
            ensure!(
                kv_qjl_ptr != 0,
                "TurboQuant format {fmt:?} requires non-null kv_qjl_ptr"
            );
            kv_qjl_ptr
        } else {
            0
        };
        let func = match fmt {
            TurboQuantFormat::Tq2Qjl => &self.sparse_attn_tq2qjl_hd512,
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => &self.sparse_attn_tq3_hd512,
        };
        let mut a = KernelArgs::default();
        a.u64(q_bf16_ptr)
            .u64(kv_codes_ptr)
            .u64(qjl_ptr)
            .u64(kv_norms_ptr)
            .u64(row_indices_ptr)
            .u64(attn_sink_ptr)
            .u64(out_bf16_ptr)
            .i32(i32::try_from(kv_len).context("kv_len exceeds i32")?)
            .f32(inv_sqrt_d);
        // SAFETY: exact ABI match for `laminar_turboquant_sparse_attn_{tq2qjl,tq3}_hd512_bf16`.
        // 4 warps (128 threads) per head split KV positions stride-4 with 1 shared-mem merge.
        unsafe {
            a.launch(
                stream,
                func,
                lcfg((u32::try_from(n_heads)?, 1, 1), (128, 1, 1)),
            )?;
        }
        Ok(())
    }
}

/// Device-resident SoA `TurboQuant` KV cache buffer (`head_dim = 512`) holding `capacity` token
/// rows:
/// - `Tq3`: `192 B` codes + `8 B` aligned `__half2` norms = **`200 B/tok`** (`-30.6%` vs NVFP4 `288 B/tok`)
/// - `Tq2Qjl`: `128 B` codes + `64 B` QJL + `8 B` norms = **`200 B/tok`** (`-30.6%` vs NVFP4)
/// - `Tq3Qjl`: `192 B` codes + `64 B` QJL + `8 B` norms = **`264 B/tok`** (`-8.3%` vs NVFP4)
pub struct CudaTurboQuantKvBuffer {
    format: TurboQuantFormat,
    capacity: usize,
    codes: CudaSlice<u8>,
    qjl: CudaSlice<u8>,
    /// Stored as `2 * capacity` packed `__half2` (`u32`, low = `sigma`, high = `gamma`).
    norms: CudaSlice<u32>,
}

impl CudaTurboQuantKvBuffer {
    /// Allocates a zero-initialized `TurboQuant` GPU KV buffer for `capacity` tokens.
    pub fn alloc(
        stream: &Arc<CudaStream>,
        format: TurboQuantFormat,
        capacity: usize,
    ) -> Result<Self> {
        let cap = capacity.max(1);
        let code_stride = format.code_bytes(TURBOQUANT_CUDA_HEAD_DIM);
        let qjl_stride = format.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM);
        let codes = stream.alloc_zeros::<u8>(cap * code_stride)?;
        let qjl = if qjl_stride > 0 {
            stream.alloc_zeros::<u8>(cap * qjl_stride)?
        } else {
            stream.alloc_zeros::<u8>(1)?
        };
        let norms = stream.alloc_zeros::<u32>(cap * 2)?;
        Ok(Self {
            format,
            capacity: cap,
            codes,
            qjl,
            norms,
        })
    }

    /// Returns the compression format.
    #[must_use]
    pub const fn format(&self) -> TurboQuantFormat {
        self.format
    }

    /// Returns the allocated token capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the bytes per token in GPU SoA storage (`200 B` for `Tq3`/`Tq2Qjl`, `264 B` for `Tq3Qjl`).
    #[must_use]
    pub const fn gpu_bytes_per_token(format: TurboQuantFormat) -> usize {
        format.code_bytes(TURBOQUANT_CUDA_HEAD_DIM) + format.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM) + 8
    }

    /// Total GPU VRAM allocated by this buffer in bytes.
    #[must_use]
    pub fn vram_bytes(&self) -> usize {
        self.codes.len()
            + if self.format.has_qjl() {
                self.qjl.len()
            } else {
                0
            }
            + self.norms.len() * size_of::<u32>()
    }

    /// Device pointer to packed Stage-1 codes `[capacity, code_bytes]`.
    #[must_use]
    pub fn codes_ptr(&self, stream: &Arc<CudaStream>) -> u64 {
        self.codes.device_ptr(stream).0
    }

    /// Device pointer to packed Stage-2 QJL signs `[capacity, 64]`, or `0` for `Tq3`.
    #[must_use]
    pub fn qjl_ptr(&self, stream: &Arc<CudaStream>) -> u64 {
        if self.format.has_qjl() {
            self.qjl.device_ptr(stream).0
        } else {
            0
        }
    }

    /// Device pointer to packed `__half2` norms `[capacity, 2]`.
    #[must_use]
    pub fn norms_ptr(&self, stream: &Arc<CudaStream>) -> u64 {
        self.norms.device_ptr(stream).0
    }

    /// Encodes `n_toks` BF16 rows from `src_bf16_ptr` directly into rows `[start_row..start_row+n_toks]`.
    pub fn encode_rows_at(
        &self,
        kernels: &CudaTurboQuantKernels,
        stream: &Arc<CudaStream>,
        src_bf16_ptr: u64,
        start_row: usize,
        n_toks: usize,
    ) -> Result<()> {
        if n_toks == 0 {
            return Ok(());
        }
        ensure!(
            start_row + n_toks <= self.capacity,
            "TurboQuant KV buffer overflow: {} + {} > {}",
            start_row,
            n_toks,
            self.capacity
        );
        let code_stride = self.format.code_bytes(TURBOQUANT_CUDA_HEAD_DIM);
        let qjl_stride = self.format.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM);
        let dst_codes_ptr = self.codes_ptr(stream) + (start_row * code_stride) as u64;
        let dst_qjl_ptr = if qjl_stride > 0 {
            self.qjl_ptr(stream) + (start_row * qjl_stride) as u64
        } else {
            0
        };
        let dst_norms_ptr = self.norms_ptr(stream) + (start_row * 2 * size_of::<u32>()) as u64;
        kernels.launch_encode_hd512(
            stream,
            self.format,
            src_bf16_ptr,
            dst_codes_ptr,
            dst_qjl_ptr,
            dst_norms_ptr,
            n_toks,
        )
    }

    /// Grows capacity to at least `min_cap` tokens, preserving existing `[0..valid_rows]` rows.
    pub fn ensure_capacity(
        &mut self,
        stream: &Arc<CudaStream>,
        min_cap: usize,
        valid_rows: usize,
    ) -> Result<()> {
        if min_cap <= self.capacity {
            return Ok(());
        }
        let new_cap = min_cap.next_power_of_two();
        let mut next = Self::alloc(stream, self.format, new_cap)?;
        let copy_rows = valid_rows.min(self.capacity);
        if copy_rows > 0 {
            let code_stride = self.format.code_bytes(TURBOQUANT_CUDA_HEAD_DIM);
            stream.memcpy_dtod(
                &self.codes.slice(0..copy_rows * code_stride),
                &mut next.codes.slice_mut(0..copy_rows * code_stride),
            )?;
            if self.format.has_qjl() {
                let qjl_stride = self.format.qjl_bytes(TURBOQUANT_CUDA_HEAD_DIM);
                stream.memcpy_dtod(
                    &self.qjl.slice(0..copy_rows * qjl_stride),
                    &mut next.qjl.slice_mut(0..copy_rows * qjl_stride),
                )?;
            }
            stream.memcpy_dtod(
                &self.norms.slice(0..copy_rows * 2),
                &mut next.norms.slice_mut(0..copy_rows * 2),
            )?;
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gpu;
    use crate::turboquant::{
        decode_turboquant_rotated_mse_f32, dot_turboquant_rotated_f32, encode_turboquant_f32,
        rht1_inverse, rotate_query_f32,
    };
    use half::{bf16, f16};

    fn synthetic_outlier_kv(n_toks: usize, hd: usize, seed: u64) -> Vec<bf16> {
        let mut state = seed;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u1 = (((state >> 40) as f32) + 0.5) / 16_777_216.0;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u2 = ((state >> 40) as f32) / 16_777_216.0;
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        let mut out = Vec::with_capacity(n_toks * hd);
        let mut row = vec![0.0f32; hd];
        for _ in 0..n_toks {
            let mut sq = 0.0f32;
            for (d, slot) in row.iter_mut().enumerate() {
                let mut v = next_f32() * 0.5;
                // Inject realistic 25x outlier channels (mirroring RoPE/sink channels),
                // then apply unit-RMS normalization just like DeepSeek-V4.1's q_norm / kv_norm.
                if d == 3 || d == 17 || d == 261 || d == 389 {
                    v *= 25.0;
                }
                *slot = v;
                sq = v.mul_add(v, sq);
            }
            let inv_rms = 1.0 / (sq / hd as f32).sqrt().max(1e-6);
            for &v in &row {
                out.push(bf16::from_f32(v * inv_rms));
            }
        }
        out
    }

    fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-18)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test reference helper mirroring CUDA sparse attention kernel signature"
    )]
    fn cpu_turboquant_sparse_attn(
        fmt: TurboQuantFormat,
        q_bf16: &[bf16],
        kv_packed: &[u8],
        row_indices: Option<&[i32]>,
        attn_sink: Option<&[f32]>,
        n_heads: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Vec<f32> {
        let hd = TURBOQUANT_CUDA_HEAD_DIM;
        let tok_b = fmt.token_bytes(hd);
        let mut out = vec![0.0f32; n_heads * hd];
        let mut q1 = vec![0.0f32; hd];
        let mut q2 = vec![0.0f32; hd];
        let mut v_rot = vec![0.0f32; hd];
        let mut acc_rot = vec![0.0f32; hd];

        for h in 0..n_heads {
            let q_f32: Vec<f32> = q_bf16[h * hd..(h + 1) * hd]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            rotate_query_f32(&q_f32, &mut q1, &mut q2);
            acc_rot.fill(0.0);
            let mut m_max = attn_sink.map_or(-1e30f32, |s| s[h]);
            let mut l_sum = if attn_sink.is_some() { 1.0f32 } else { 0.0f32 };

            for t in 0..kv_len {
                let Some(row_u) = row_indices.map_or(Some(t), |idxs| usize::try_from(idxs[t]).ok())
                else {
                    continue;
                };
                let tok = &kv_packed[row_u * tok_b..(row_u + 1) * tok_b];
                let score = dot_turboquant_rotated_f32(fmt, &q1, &q2, tok) * inv_sqrt_d;
                let new_max = m_max.max(score);
                let alpha = (m_max - new_max).exp();
                let prob = (score - new_max).exp();
                l_sum = l_sum.mul_add(alpha, prob);
                m_max = new_max;
                decode_turboquant_rotated_mse_f32(fmt, tok, hd, &mut v_rot);
                for i in 0..hd {
                    acc_rot[i] = acc_rot[i].mul_add(alpha, prob * v_rot[i]);
                }
            }
            let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
            for x in &mut acc_rot {
                *x *= inv_l;
            }
            rht1_inverse(&acc_rot, &mut out[h * hd..(h + 1) * hd]);
        }
        out
    }

    fn fp64_exact_sparse_attn(
        q_bf16: &[bf16],
        kv_bf16: &[bf16],
        row_indices: Option<&[i32]>,
        attn_sink: Option<&[f32]>,
        n_heads: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Vec<f32> {
        let hd = TURBOQUANT_CUDA_HEAD_DIM;
        let scale = f64::from(inv_sqrt_d);
        let mut out = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let mut scores = Vec::with_capacity(kv_len);
            let mut m_max = attn_sink.map_or(f64::NEG_INFINITY, |s| f64::from(s[h]));
            for t in 0..kv_len {
                let Some(row_u) = row_indices.map_or(Some(t), |idxs| usize::try_from(idxs[t]).ok())
                else {
                    scores.push(f64::NEG_INFINITY);
                    continue;
                };
                let mut dot = 0.0f64;
                let q_off = h * hd;
                let k_off = row_u * hd;
                for i in 0..hd {
                    dot += f64::from(q_bf16[q_off + i].to_f32())
                        * f64::from(kv_bf16[k_off + i].to_f32());
                }
                let sc = dot * scale;
                if sc > m_max {
                    m_max = sc;
                }
                scores.push(sc);
            }
            let mut acc = vec![0.0f64; hd];
            let mut l_sum = attn_sink.map_or(0.0f64, |s| (f64::from(s[h]) - m_max).exp());
            for (t, &sc) in scores.iter().enumerate() {
                if !sc.is_finite() {
                    continue;
                }
                let row = row_indices.map_or(t, |idxs| usize::try_from(idxs[t]).unwrap());
                let p = (sc - m_max).exp();
                l_sum += p;
                let v_off = row * hd;
                for i in 0..hd {
                    acc[i] += p * f64::from(kv_bf16[v_off + i].to_f32());
                }
            }
            let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
            for i in 0..hd {
                out[h * hd + i] = (acc[i] * inv_l) as f32;
            }
        }
        out
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive end-to-end CUDA encode, dense/sparse+sink parity, and RTX throughput test"
    )]
    fn cuda_turboquant_encode_and_sparse_attn_parity() {
        let gpu = Gpu::new(0).expect("CUDA GPU required");
        let stream = gpu.stream();
        let kernels = CudaTurboQuantKernels::compile_and_load(gpu.context(), &gpu.arch_caps())
            .expect("compile/load TurboQuant CUDA kernels");

        let hd = TURBOQUANT_CUDA_HEAD_DIM;
        let n_kv = 256usize;
        let n_heads = 16usize;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let kv_bf16 = synthetic_outlier_kv(n_kv, hd, 0x000A_11CE_5EED_1234);
        let q_bf16 = synthetic_outlier_kv(n_heads, hd, 0xBEEF_CAFE_5678);
        let kv_u16: Vec<u16> = kv_bf16.iter().map(|v| v.to_bits()).collect();
        let q_u16: Vec<u16> = q_bf16.iter().map(|v| v.to_bits()).collect();
        let kv_dev = stream.clone_htod(&kv_u16).unwrap();
        let q_dev = stream.clone_htod(&q_u16).unwrap();

        // Sparse indices with `-1` sentinels + duplicate/out-of-order rows + non-zero attn_sink.
        let sparse_idxs: Vec<i32> = (0..96)
            .map(|i| {
                if i % 7 == 0 {
                    -1
                } else {
                    i32::try_from((i * 19 + 5) % n_kv).unwrap()
                }
            })
            .collect();
        let sparse_idxs_dev = stream.clone_htod(&sparse_idxs).unwrap();
        let sinks: Vec<f32> = (0..n_heads).map(|h| -1.5 + 0.2 * (h as f32)).collect();
        let sinks_dev = stream.clone_htod(&sinks).unwrap();

        let exact_dense =
            fp64_exact_sparse_attn(&q_bf16, &kv_bf16, None, None, n_heads, n_kv, inv_sqrt_d);
        let exact_sparse = fp64_exact_sparse_attn(
            &q_bf16,
            &kv_bf16,
            Some(&sparse_idxs),
            Some(&sinks),
            n_heads,
            sparse_idxs.len(),
            inv_sqrt_d,
        );

        for (fmt, min_fp64_cos) in [
            (TurboQuantFormat::Tq3, 0.985f64),
            (TurboQuantFormat::Tq2Qjl, 0.960f64),
            (TurboQuantFormat::Tq3Qjl, 0.990f64),
        ] {
            let buf = CudaTurboQuantKvBuffer::alloc(stream, fmt, n_kv).unwrap();
            buf.encode_rows_at(&kernels, stream, kv_dev.device_ptr(stream).0, 0, n_kv)
                .unwrap();

            // 1. Verify CUDA encode matches CPU reference (`codes`, `qjl`, `norms`).
            let tok_b = fmt.token_bytes(hd);
            let code_b = fmt.code_bytes(hd);
            let qjl_b = fmt.qjl_bytes(hd);
            let mut cpu_packed = vec![0u8; n_kv * tok_b];
            for t in 0..n_kv {
                let row: Vec<f32> = kv_bf16[t * hd..(t + 1) * hd]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
                encode_turboquant_f32(fmt, &row, &mut cpu_packed[t * tok_b..(t + 1) * tok_b]);
            }

            let gpu_codes = stream.clone_dtoh(&buf.codes).unwrap();
            let gpu_norms = stream.clone_dtoh(&buf.norms).unwrap();
            let gpu_qjl = if fmt.has_qjl() {
                stream.clone_dtoh(&buf.qjl).unwrap()
            } else {
                Vec::new()
            };

            let mut code_exact_bytes = 0usize;
            for t in 0..n_kv {
                let cpu_tok = &cpu_packed[t * tok_b..(t + 1) * tok_b];
                let gpu_c = &gpu_codes[t * code_b..(t + 1) * code_b];
                for (&a, &b) in cpu_tok[..code_b].iter().zip(gpu_c) {
                    if a == b {
                        code_exact_bytes += 1;
                    }
                }
                let norms_cpu = &cpu_tok[code_b + qjl_b..];
                for blk in 0..2 {
                    let g_word = gpu_norms[t * 2 + blk];
                    let g_sig = f16::from_bits((g_word & 0xFFFF) as u16).to_f32();
                    let g_gam = f16::from_bits((g_word >> 16) as u16).to_f32();
                    let off = if fmt.has_qjl() { blk * 4 } else { blk * 2 };
                    let c_sig = f16::from_le_bytes([norms_cpu[off], norms_cpu[off + 1]]).to_f32();
                    assert!(
                        (g_sig - c_sig).abs() <= 1e-2,
                        "{fmt:?} tok {t} blk {blk} sigma mismatch: gpu={g_sig} cpu={c_sig}"
                    );
                    if fmt.has_qjl() {
                        let c_gam =
                            f16::from_le_bytes([norms_cpu[off + 2], norms_cpu[off + 3]]).to_f32();
                        assert!(
                            (g_gam - c_gam).abs() <= 2e-2,
                            "{fmt:?} tok {t} blk {blk} gamma mismatch: gpu={g_gam} cpu={c_gam}"
                        );
                    }
                }
            }
            let exact_frac = code_exact_bytes as f64 / (n_kv * code_b) as f64;
            assert!(
                exact_frac > 0.995,
                "{fmt:?} CUDA vs CPU code byte exactness too low: {exact_frac:.5}"
            );
            if fmt.has_qjl() {
                let mut qjl_match_bits = 0usize;
                for t in 0..n_kv {
                    let cpu_q = &cpu_packed[t * tok_b + code_b..t * tok_b + code_b + qjl_b];
                    let gpu_q = &gpu_qjl[t * qjl_b..(t + 1) * qjl_b];
                    for (&a, &b) in cpu_q.iter().zip(gpu_q) {
                        qjl_match_bits += (8 - (a ^ b).count_ones()) as usize;
                    }
                }
                let qjl_frac = qjl_match_bits as f64 / (n_kv * hd) as f64;
                assert!(
                    qjl_frac > 0.998,
                    "{fmt:?} CUDA vs CPU QJL sign bit match too low: {qjl_frac:.5}"
                );
            }

            // 2. Dense attention parity (CUDA == CPU TurboQuant == FP64 reference).
            let out_dev = stream.alloc_zeros::<u16>(n_heads * hd).unwrap();
            kernels
                .launch_sparse_attn_hd512(
                    stream,
                    fmt,
                    q_dev.device_ptr(stream).0,
                    buf.codes_ptr(stream),
                    buf.qjl_ptr(stream),
                    buf.norms_ptr(stream),
                    0,
                    0,
                    out_dev.device_ptr(stream).0,
                    n_heads,
                    n_kv,
                    inv_sqrt_d,
                )
                .unwrap();
            let gpu_dense_f32: Vec<f32> = stream
                .clone_dtoh(&out_dev)
                .unwrap()
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32())
                .collect();
            let cpu_dense = cpu_turboquant_sparse_attn(
                fmt,
                &q_bf16,
                &cpu_packed,
                None,
                None,
                n_heads,
                n_kv,
                inv_sqrt_d,
            );
            let cos_cpu = cosine_f64(&gpu_dense_f32, &cpu_dense);
            let cos_fp64 = cosine_f64(&gpu_dense_f32, &exact_dense);
            assert!(
                cos_cpu > 0.9999,
                "{fmt:?} dense CUDA vs CPU TurboQuant cos={cos_cpu:.6}"
            );
            assert!(
                cos_fp64 > min_fp64_cos,
                "{fmt:?} dense CUDA vs FP64 cos={cos_fp64:.6} < {min_fp64_cos}"
            );

            // 3. Indirect sparse attention with `-1` sentinels + `attn_sink`.
            kernels
                .launch_sparse_attn_hd512(
                    stream,
                    fmt,
                    q_dev.device_ptr(stream).0,
                    buf.codes_ptr(stream),
                    buf.qjl_ptr(stream),
                    buf.norms_ptr(stream),
                    sparse_idxs_dev.device_ptr(stream).0,
                    sinks_dev.device_ptr(stream).0,
                    out_dev.device_ptr(stream).0,
                    n_heads,
                    sparse_idxs.len(),
                    inv_sqrt_d,
                )
                .unwrap();
            let gpu_sparse_f32: Vec<f32> = stream
                .clone_dtoh(&out_dev)
                .unwrap()
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32())
                .collect();
            let cpu_sparse = cpu_turboquant_sparse_attn(
                fmt,
                &q_bf16,
                &cpu_packed,
                Some(&sparse_idxs),
                Some(&sinks),
                n_heads,
                sparse_idxs.len(),
                inv_sqrt_d,
            );
            let cos_sparse_cpu = cosine_f64(&gpu_sparse_f32, &cpu_sparse);
            let cos_sparse_fp64 = cosine_f64(&gpu_sparse_f32, &exact_sparse);
            assert!(
                cos_sparse_cpu > 0.9999,
                "{fmt:?} sparse+sink CUDA vs CPU TurboQuant cos={cos_sparse_cpu:.6}"
            );
            assert!(
                cos_sparse_fp64 > min_fp64_cos,
                "{fmt:?} sparse+sink CUDA vs FP64 cos={cos_sparse_fp64:.6} < {min_fp64_cos}"
            );
        }

        // 4. Live RTX throughput & NVFP4 B16 head-to-head comparison (`H=64, KV=2048, D=512`).
        let bench_h = 64usize;
        let bench_kv = 2048usize;
        let kv_bench = synthetic_outlier_kv(bench_kv, hd, 0x1234_5678_9ABC);
        let q_bench = synthetic_outlier_kv(bench_h, hd, 0x9ABC_DEF0_1234);
        let kv_bench_u16: Vec<u16> = kv_bench.iter().map(|v| v.to_bits()).collect();
        let q_bench_u16: Vec<u16> = q_bench.iter().map(|v| v.to_bits()).collect();
        let kv_bench_dev = stream.clone_htod(&kv_bench_u16).unwrap();
        let q_bench_dev = stream.clone_htod(&q_bench_u16).unwrap();
        let out_bench_dev = stream.alloc_zeros::<u16>(bench_h * hd).unwrap();
        let exact_bench = fp64_exact_sparse_attn(
            &q_bench, &kv_bench, None, None, bench_h, bench_kv, inv_sqrt_d,
        );

        // NVFP4 B16 reference on the exact same 30x-outlier KV vectors.
        let nvfp4_fmt = crate::nvme_sparse_kv::NvmeKvBlockFormat::Nvfp4B16 { head_dim: hd };
        let mut nvfp4_buf = vec![0u8; nvfp4_fmt.token_bytes()];
        let mut kv_nvfp4_bf16 = Vec::with_capacity(bench_kv * hd);
        let mut tmp_f32 = vec![0.0f32; hd];
        for t in 0..bench_kv {
            let row: Vec<f32> = kv_bench[t * hd..(t + 1) * hd]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            nvfp4_fmt.encode_f32_token(&row, &mut nvfp4_buf);
            nvfp4_fmt.decode_f32_token(&nvfp4_buf, &mut tmp_f32);
            kv_nvfp4_bf16.extend(tmp_f32.iter().map(|&v| bf16::from_f32(v)));
        }
        let nvfp4_attn = fp64_exact_sparse_attn(
            &q_bench,
            &kv_nvfp4_bf16,
            None,
            None,
            bench_h,
            bench_kv,
            inv_sqrt_d,
        );
        let nvfp4_cos = cosine_f64(&nvfp4_attn, &exact_bench);
        eprintln!(
            "[TurboQuant bench H={bench_h} KV={bench_kv} D={hd}] NVFP4-B16 (288 B/tok): cos_vs_fp64={nvfp4_cos:.5}"
        );

        for fmt in [
            TurboQuantFormat::Tq3,
            TurboQuantFormat::Tq2Qjl,
            TurboQuantFormat::Tq3Qjl,
        ] {
            let buf = CudaTurboQuantKvBuffer::alloc(stream, fmt, bench_kv).unwrap();
            buf.encode_rows_at(
                &kernels,
                stream,
                kv_bench_dev.device_ptr(stream).0,
                0,
                bench_kv,
            )
            .unwrap();
            for _ in 0..5 {
                kernels
                    .launch_sparse_attn_hd512(
                        stream,
                        fmt,
                        q_bench_dev.device_ptr(stream).0,
                        buf.codes_ptr(stream),
                        buf.qjl_ptr(stream),
                        buf.norms_ptr(stream),
                        0,
                        0,
                        out_bench_dev.device_ptr(stream).0,
                        bench_h,
                        bench_kv,
                        inv_sqrt_d,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let iters = 50usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                kernels
                    .launch_sparse_attn_hd512(
                        stream,
                        fmt,
                        q_bench_dev.device_ptr(stream).0,
                        buf.codes_ptr(stream),
                        buf.qjl_ptr(stream),
                        buf.norms_ptr(stream),
                        0,
                        0,
                        out_bench_dev.device_ptr(stream).0,
                        bench_h,
                        bench_kv,
                        inv_sqrt_d,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();
            let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let gpu_out: Vec<f32> = stream
                .clone_dtoh(&out_bench_dev)
                .unwrap()
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32())
                .collect();
            let cos = cosine_f64(&gpu_out, &exact_bench);
            eprintln!(
                "[TurboQuant bench H={bench_h} KV={bench_kv} D={hd}] {fmt:?} ({} B/tok GPU, {} B/tok NVMe): attn={avg_ms:.3} ms, cos_vs_fp64={cos:.5}",
                CudaTurboQuantKvBuffer::gpu_bytes_per_token(fmt),
                fmt.token_bytes(hd),
            );
            let min_bench_cos = match fmt {
                TurboQuantFormat::Tq3Qjl => 0.990,
                TurboQuantFormat::Tq3 => 0.985,
                TurboQuantFormat::Tq2Qjl => 0.960,
            };
            assert!(
                cos > min_bench_cos,
                "expected {fmt:?} bench cos ({cos:.5}) > {min_bench_cos} on 30x outlier channels (NVFP4={nvfp4_cos:.5})"
            );
        }
    }
}
