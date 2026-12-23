//! Apple Silicon Metal (MSL 3.1) dispatcher, unified-memory KV buffer, and live parity tests
//! for Laminar's canonical **`TurboQuant`** (`PolarQuant`/FWHT + 2/3-bit Gaussian Lloyd-Max +
//! 1-bit `QJL` unbiased inner-product residual) KV cache kernels (`head_dim = 512`).
//!
//! All MSL 3.1 device code is emitted by `laminar-core` via
//! [`siphon_kernels::emit_turboquant_metal_source`] (zero handwritten `.metal` files in Siphon).

use anyhow::{Context as _, Result, ensure};

use crate::metal::device::{
    MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
};
use crate::turboquant::TurboQuantFormat;

/// Fixed head dimension supported by Laminar's SIMD-register `FWHT-256 x 2` Metal kernels.
pub const TURBOQUANT_METAL_HEAD_DIM: usize = 512;

#[repr(C)]
#[derive(Clone, Copy)]
struct TurboQuantEncodeParams {
    n_toks: u32,
    use_qjl: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TurboQuantAttnParams {
    kv_len: u32,
    use_qjl: u32,
    use_row_indices: u32,
    use_attn_sink: u32,
    inv_sqrt_d: f32,
}

/// Compiled Apple Silicon Metal pipelines for Laminar's canonical `TurboQuant` KV kernel family.
pub struct MetalTurboQuantKernels {
    _library: MetalLibrary,
    encode_tq2qjl_hd512: MetalPipeline,
    encode_tq3_hd512: MetalPipeline,
    sparse_attn_tq2qjl_hd512: MetalPipeline,
    sparse_attn_tq3_hd512: MetalPipeline,
    dummy_buf: MetalBuffer,
}

impl MetalTurboQuantKernels {
    /// Emits and compiles Laminar's canonical `TurboQuant` MSL 3.1 shader bundle on `dev`.
    pub fn compile(dev: &MetalDevice) -> Result<Self> {
        let src = siphon_kernels::emit_turboquant_metal_source()
            .context("emitting Laminar canonical TurboQuant Metal shader source")?;
        let lib = dev
            .compile_source(&src)
            .context("compiling Laminar canonical TurboQuant Metal shaders")?;
        let req = |name: &str| {
            dev.create_pipeline(&lib, name)
                .with_context(|| format!("creating Metal pipeline `{name}`"))
        };
        let dummy_buf = dev
            .alloc_buffer(64)
            .context("allocating 64-byte dummy Metal buffer for optional bindings")?;
        Ok(Self {
            encode_tq2qjl_hd512: req("laminar_turboquant_encode_tq2qjl_hd512_bf16")?,
            encode_tq3_hd512: req("laminar_turboquant_encode_tq3_hd512_bf16")?,
            sparse_attn_tq2qjl_hd512: req("laminar_turboquant_sparse_attn_tq2qjl_hd512_bf16")?,
            sparse_attn_tq3_hd512: req("laminar_turboquant_sparse_attn_tq3_hd512_bf16")?,
            dummy_buf,
            _library: lib,
        })
    }

    /// Dispatches `n_toks` BF16 KV rows (`[n_toks, 512]`) into split SoA `TurboQuant` Metal
    /// buffers (`dst_codes`, optional `dst_qjl`, and `dst_norms` of `[n_toks, 2]` `half2`).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings with byte offsets"
    )]
    pub fn dispatch_encode_hd512(
        &self,
        cmd: &mut MetalCmdEncoder,
        fmt: TurboQuantFormat,
        src_bf16: (&MetalBuffer, u64),
        dst_codes: (&MetalBuffer, u64),
        dst_qjl: Option<(&MetalBuffer, u64)>,
        dst_norms: (&MetalBuffer, u64),
        n_toks: usize,
    ) -> Result<()> {
        if n_toks == 0 {
            return Ok(());
        }
        let qjl_binding = if fmt.has_qjl() {
            dst_qjl.ok_or_else(|| {
                anyhow::anyhow!("TurboQuant format {fmt:?} requires dst_qjl Metal buffer")
            })?
        } else {
            (&self.dummy_buf, 0)
        };
        let pso = match fmt {
            TurboQuantFormat::Tq2Qjl => &self.encode_tq2qjl_hd512,
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => &self.encode_tq3_hd512,
        };
        let params = TurboQuantEncodeParams {
            n_toks: u32::try_from(n_toks).context("n_toks exceeds u32")?,
            use_qjl: u32::from(fmt.has_qjl()),
        };
        cmd.dispatch(
            pso,
            (params.n_toks, 1, 1),
            (64, 1, 1),
            &[src_bf16, dst_codes, qjl_binding, dst_norms],
            Some(&params),
        );
        Ok(())
    }

    /// Dispatches single-query multi-head `TurboQuant` attention directly in rotated space
    /// (`q_all: [n_heads, 512]` BF16 -> `out_all: [n_heads, 512]` BF16) using 4-simdgroup
    /// split-KV reduction.
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit Metal buffer bindings for sparse attention with optional indices and sink"
    )]
    pub fn dispatch_sparse_attn_hd512(
        &self,
        cmd: &mut MetalCmdEncoder,
        fmt: TurboQuantFormat,
        q_bf16: (&MetalBuffer, u64),
        kv_codes: (&MetalBuffer, u64),
        kv_qjl: Option<(&MetalBuffer, u64)>,
        kv_norms: (&MetalBuffer, u64),
        row_indices: Option<(&MetalBuffer, u64)>,
        attn_sink: Option<(&MetalBuffer, u64)>,
        out_bf16: (&MetalBuffer, u64),
        n_heads: usize,
        kv_len: usize,
        inv_sqrt_d: f32,
    ) -> Result<()> {
        if n_heads == 0 {
            return Ok(());
        }
        let qjl_binding = if fmt.has_qjl() {
            kv_qjl.ok_or_else(|| {
                anyhow::anyhow!("TurboQuant format {fmt:?} requires kv_qjl Metal buffer")
            })?
        } else {
            (&self.dummy_buf, 0)
        };
        let idx_binding = row_indices.unwrap_or((&self.dummy_buf, 0));
        let sink_binding = attn_sink.unwrap_or((&self.dummy_buf, 0));
        let pso = match fmt {
            TurboQuantFormat::Tq2Qjl => &self.sparse_attn_tq2qjl_hd512,
            TurboQuantFormat::Tq3 | TurboQuantFormat::Tq3Qjl => &self.sparse_attn_tq3_hd512,
        };
        let params = TurboQuantAttnParams {
            kv_len: u32::try_from(kv_len).context("kv_len exceeds u32")?,
            use_qjl: u32::from(fmt.has_qjl()),
            use_row_indices: u32::from(row_indices.is_some()),
            use_attn_sink: u32::from(attn_sink.is_some()),
            inv_sqrt_d,
        };
        cmd.dispatch(
            pso,
            (u32::try_from(n_heads).context("n_heads exceeds u32")?, 1, 1),
            (128, 1, 1),
            &[
                q_bf16,
                kv_codes,
                qjl_binding,
                kv_norms,
                idx_binding,
                sink_binding,
                out_bf16,
            ],
            Some(&params),
        );
        Ok(())
    }
}

/// Unified-memory SoA `TurboQuant` KV cache buffer (`head_dim = 512`) for Apple Silicon Metal:
/// - `Tq3`: `192 B` codes + `8 B` aligned `half2` norms = **`200 B/tok`** (`-30.6%` vs NVFP4 `288 B/tok`)
/// - `Tq2Qjl`: `128 B` codes + `64 B` QJL + `8 B` norms = **`200 B/tok`**
/// - `Tq3Qjl`: `192 B` codes + `64 B` QJL + `8 B` norms = **`264 B/tok`**
pub struct MetalTurboQuantKvBuffer {
    format: TurboQuantFormat,
    capacity: usize,
    codes: MetalBuffer,
    qjl: Option<MetalBuffer>,
    /// Packed `2 * capacity` `half2` (`u32`, low = `sigma`, high = `gamma`).
    norms: MetalBuffer,
}

impl MetalTurboQuantKvBuffer {
    /// Allocates a unified-memory `TurboQuant` Metal KV buffer for `capacity` tokens.
    pub fn alloc(dev: &MetalDevice, format: TurboQuantFormat, capacity: usize) -> Result<Self> {
        let cap = capacity.max(1);
        let code_stride = format.code_bytes(TURBOQUANT_METAL_HEAD_DIM);
        let qjl_stride = format.qjl_bytes(TURBOQUANT_METAL_HEAD_DIM);
        let codes = dev.alloc_buffer(cap * code_stride)?;
        let qjl = if qjl_stride > 0 {
            Some(dev.alloc_buffer(cap * qjl_stride)?)
        } else {
            None
        };
        let norms = dev.alloc_buffer(cap * 8)?;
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

    /// Returns bytes per token in unified-memory SoA storage.
    #[must_use]
    pub const fn gpu_bytes_per_token(format: TurboQuantFormat) -> usize {
        format.code_bytes(TURBOQUANT_METAL_HEAD_DIM)
            + format.qjl_bytes(TURBOQUANT_METAL_HEAD_DIM)
            + 8
    }

    /// Total allocated Metal buffer bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.qjl.as_ref().map_or(0, MetalBuffer::len) + self.norms.len()
    }

    /// Underlying codes Metal buffer.
    #[must_use]
    pub const fn codes(&self) -> &MetalBuffer {
        &self.codes
    }

    /// Optional underlying QJL Metal buffer.
    #[must_use]
    pub const fn qjl(&self) -> Option<&MetalBuffer> {
        self.qjl.as_ref()
    }

    /// Underlying `half2` norms Metal buffer.
    #[must_use]
    pub const fn norms(&self) -> &MetalBuffer {
        &self.norms
    }

    /// Dispatches encoding of `n_toks` BF16 rows from `src_bf16` directly into `[start_row..start_row+n_toks]`.
    pub fn encode_rows_at(
        &self,
        kernels: &MetalTurboQuantKernels,
        cmd: &mut MetalCmdEncoder,
        src_bf16: (&MetalBuffer, u64),
        start_row: usize,
        n_toks: usize,
    ) -> Result<()> {
        if n_toks == 0 {
            return Ok(());
        }
        ensure!(
            start_row + n_toks <= self.capacity,
            "Metal TurboQuant KV buffer overflow: {} + {} > {}",
            start_row,
            n_toks,
            self.capacity
        );
        let code_stride = self.format.code_bytes(TURBOQUANT_METAL_HEAD_DIM);
        let qjl_stride = self.format.qjl_bytes(TURBOQUANT_METAL_HEAD_DIM);
        let qjl_bind = self
            .qjl
            .as_ref()
            .map(|b| (b, (start_row * qjl_stride) as u64));
        kernels.dispatch_encode_hd512(
            cmd,
            self.format,
            src_bf16,
            (&self.codes, (start_row * code_stride) as u64),
            qjl_bind,
            (&self.norms, (start_row * 8) as u64),
            n_toks,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        reason = "test reference helper mirroring Metal sparse attention kernel signature"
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
        let hd = TURBOQUANT_METAL_HEAD_DIM;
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

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive Apple Silicon Metal TurboQuant encode + dense/sparse+sink parity test"
    )]
    fn metal_turboquant_encode_and_sparse_attn_parity() {
        let dev = MetalDevice::system_default().expect("Apple Silicon Metal device");
        let kernels = MetalTurboQuantKernels::compile(&dev).expect("compile Metal TurboQuant");

        let hd = TURBOQUANT_METAL_HEAD_DIM;
        let n_kv = 128usize;
        let n_heads = 16usize;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let kv_bf16 = synthetic_outlier_kv(n_kv, hd, 0x000A_11CE_5EED_1234);
        let q_bf16 = synthetic_outlier_kv(n_heads, hd, 0xBEEF_CAFE_5678);
        let kv_u16: Vec<u16> = kv_bf16.iter().map(|v| v.to_bits()).collect();
        let q_u16: Vec<u16> = q_bf16.iter().map(|v| v.to_bits()).collect();

        let mut kv_buf = dev.alloc_buffer(kv_u16.len() * 2).unwrap();
        for (dst, &val) in kv_buf
            .as_bytes_mut()
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&kv_u16)
        {
            *dst = val.to_le_bytes();
        }
        let mut q_buf = dev.alloc_buffer(q_u16.len() * 2).unwrap();
        for (dst, &val) in q_buf
            .as_bytes_mut()
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&q_u16)
        {
            *dst = val.to_le_bytes();
        }
        let out_buf = dev.alloc_buffer(n_heads * hd * 2).unwrap();

        let sparse_idxs: Vec<i32> = (0..64)
            .map(|i| {
                if i % 7 == 0 {
                    -1
                } else {
                    i32::try_from((i * 19 + 5) % n_kv).unwrap()
                }
            })
            .collect();
        let mut idx_buf = dev.alloc_buffer(sparse_idxs.len() * 4).unwrap();
        for (dst, &val) in idx_buf
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&sparse_idxs)
        {
            *dst = val.to_le_bytes();
        }

        let sinks: Vec<f32> = (0..n_heads).map(|h| -1.5 + 0.2 * (h as f32)).collect();
        let mut sink_buf = dev.alloc_buffer(sinks.len() * 4).unwrap();
        for (dst, &val) in sink_buf
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&sinks)
        {
            *dst = val.to_le_bytes();
        }

        for fmt in [
            TurboQuantFormat::Tq3,
            TurboQuantFormat::Tq2Qjl,
            TurboQuantFormat::Tq3Qjl,
        ] {
            let tq_buf = MetalTurboQuantKvBuffer::alloc(&dev, fmt, n_kv).unwrap();
            let mut cmd = dev.begin_cmd().unwrap();
            tq_buf
                .encode_rows_at(&kernels, &mut cmd, (&kv_buf, 0), 0, n_kv)
                .unwrap();
            cmd.memory_barrier();
            kernels
                .dispatch_sparse_attn_hd512(
                    &mut cmd,
                    fmt,
                    (&q_buf, 0),
                    (tq_buf.codes(), 0),
                    tq_buf.qjl().map(|b| (b, 0)),
                    (tq_buf.norms(), 0),
                    None,
                    None,
                    (&out_buf, 0),
                    n_heads,
                    n_kv,
                    inv_sqrt_d,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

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

            let gpu_codes = tq_buf.codes().as_bytes();
            let gpu_norms_bytes = tq_buf.norms().as_bytes();
            let mut exact_bytes = 0usize;
            for t in 0..n_kv {
                let cpu_tok = &cpu_packed[t * tok_b..(t + 1) * tok_b];
                for (&a, &b) in cpu_tok[..code_b]
                    .iter()
                    .zip(&gpu_codes[t * code_b..(t + 1) * code_b])
                {
                    if a == b {
                        exact_bytes += 1;
                    }
                }
                let norms_cpu = &cpu_tok[code_b + qjl_b..];
                for blk in 0..2 {
                    let g_off = (t * 2 + blk) * 4;
                    let g_sig =
                        f16::from_le_bytes([gpu_norms_bytes[g_off], gpu_norms_bytes[g_off + 1]])
                            .to_f32();
                    let off = if fmt.has_qjl() { blk * 4 } else { blk * 2 };
                    let c_sig = f16::from_le_bytes([norms_cpu[off], norms_cpu[off + 1]]).to_f32();
                    assert!(
                        (g_sig - c_sig).abs() <= 1e-2,
                        "Metal {fmt:?} tok {t} blk {blk} sigma mismatch: gpu={g_sig} cpu={c_sig}"
                    );
                }
            }
            let exact_frac = exact_bytes as f64 / (n_kv * code_b) as f64;
            assert!(
                exact_frac > 0.995,
                "Metal {fmt:?} vs CPU code exactness too low: {exact_frac:.5}"
            );

            let gpu_dense: Vec<f32> = out_buf
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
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
            let cos_dense = cosine_f64(&gpu_dense, &cpu_dense);
            assert!(
                cos_dense > 0.9999,
                "Metal {fmt:?} dense vs CPU cos={cos_dense:.6}"
            );

            // Indirect sparse with `-1` sentinels + `attn_sink`.
            let mut cmd = dev.begin_cmd().unwrap();
            kernels
                .dispatch_sparse_attn_hd512(
                    &mut cmd,
                    fmt,
                    (&q_buf, 0),
                    (tq_buf.codes(), 0),
                    tq_buf.qjl().map(|b| (b, 0)),
                    (tq_buf.norms(), 0),
                    Some((&idx_buf, 0)),
                    Some((&sink_buf, 0)),
                    (&out_buf, 0),
                    n_heads,
                    sparse_idxs.len(),
                    inv_sqrt_d,
                )
                .unwrap();
            cmd.commit_and_wait().unwrap();

            let gpu_sparse: Vec<f32> = out_buf
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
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
            let cos_sparse = cosine_f64(&gpu_sparse, &cpu_sparse);
            assert!(
                cos_sparse > 0.9999,
                "Metal {fmt:?} sparse+sink vs CPU cos={cos_sparse:.6}"
            );
        }
    }
}
