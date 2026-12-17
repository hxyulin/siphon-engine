//! Qwen 4 dense projection, PLE staging, and routed MoE execution helpers.

use super::*;

/// Single BF16 projection `(w, x, out)` dispatched through [`DenseLinear::gemm_bf16`].
pub(crate) struct Bf16Proj<'a> {
    pub(super) w: CudaView<'a, bf16>,
    pub(super) x: CudaView<'a, bf16>,
    pub(super) out: CudaViewMut<'a, bf16>,
}

impl<'a> Bf16Proj<'a> {
    pub(crate) fn new(
        w: &'a impl DeviceIn<bf16>,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            w: w.view(),
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Single dense projection `(w, x, out)` where `w` is either BF16 or per-row FP8
/// ([`Qwen4DenseMatrix`]), dispatched through [`DenseLinear::run`].
pub(crate) struct DenseProj<'a> {
    pub(super) w: &'a Qwen4DenseMatrix,
    pub(super) x: CudaView<'a, bf16>,
    pub(super) out: CudaViewMut<'a, bf16>,
}

impl<'a> DenseProj<'a> {
    pub(crate) fn new(
        w: &'a Qwen4DenseMatrix,
        x: &'a impl DeviceIn<bf16>,
        out: &'a mut impl DeviceOut<bf16>,
    ) -> Self {
        Self {
            w,
            x: x.view(),
            out: out.view_mut(),
        }
    }
}

/// Prefetches the leading `bytes` of an underlying [`Prefetch`] buffer into L2.
pub(super) struct PrefetchPrefix<'a> {
    pub(super) inner: &'a dyn Prefetch,
    pub(super) bytes: usize,
}

impl Prefetch for PrefetchPrefix<'_> {
    fn device_bytes(&self, stream: &CudaStream) -> (u64, usize) {
        let (ptr, total) = self.inner.device_bytes(stream);
        (ptr, total.min(self.bytes))
    }
}

pub(super) fn dense_prefetch(m: &Qwen4DenseMatrix) -> &dyn Prefetch {
    match m {
        Qwen4DenseMatrix::Bf16 { w, .. } => w,
        Qwen4DenseMatrix::Fp8(fp8) => &fp8.q,
        Qwen4DenseMatrix::Int8(int8) => &int8.q,
        Qwen4DenseMatrix::Nvfp4(nv) => &nv.w,
    }
}

pub(super) fn push_dense_prefetch<'a>(out: &mut Vec<&'a dyn Prefetch>, m: &'a Qwen4DenseMatrix) {
    match m {
        Qwen4DenseMatrix::Bf16 { w, .. } => out.push(w),
        Qwen4DenseMatrix::Fp8(fp8) => out.push(&fp8.q),
        Qwen4DenseMatrix::Int8(int8) => out.push(&int8.q),
        Qwen4DenseMatrix::Nvfp4(nv) => {
            out.push(&nv.w);
            out.push(&nv.s);
        }
    }
}

pub(super) fn prefetch_dense_list(
    linear: &Linear,
    stream: &CudaStream,
    mats: &[&Qwen4DenseMatrix],
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(mats.len() * 2);
    for &m in mats {
        push_dense_prefetch(&mut items, m);
    }
    linear.prefetch(stream, &items, pace)
}

pub(super) fn prefetch_dense_list_with_extra(
    linear: &Linear,
    stream: &CudaStream,
    mats: &[&Qwen4DenseMatrix],
    extra: Option<&dyn Prefetch>,
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(mats.len() * 2 + 1);
    for &m in mats {
        push_dense_prefetch(&mut items, m);
    }
    if let Some(e) = extra {
        items.push(e);
    }
    linear.prefetch(stream, &items, pace)
}

pub(super) fn prefetch_final_hc_and_lm_head(
    linear: &Linear,
    stream: &CudaStream,
    final_hc: &HyperConnectionWeights,
    lm_head: &Qwen4DenseMatrix,
    pace: Pace,
) -> anyhow::Result<()> {
    let mut items: Vec<&dyn Prefetch> = Vec::with_capacity(6);
    push_dense_prefetch(&mut items, &final_hc.input_mix_down);
    push_dense_prefetch(&mut items, &final_hc.input_mix_up);
    if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head {
        let w_prefix = PrefetchPrefix {
            inner: &nv.w,
            bytes: 21 << 20,
        };
        let s_prefix = PrefetchPrefix {
            inner: &nv.s,
            bytes: 3 << 20,
        };
        items.push(&w_prefix);
        items.push(&s_prefix);
        linear.prefetch(stream, &items, pace)
    } else {
        let lm_prefix = PrefetchPrefix {
            inner: dense_prefetch(lm_head),
            bytes: 24 << 20,
        };
        items.push(&lm_prefix);
        linear.prefetch(stream, &items, pace)
    }
}

/// Reusable device scratch for pre-quantized INT8 activations (`[max_rows, max_k]` + `[max_rows]` scales).
#[derive(Debug)]
pub(super) struct Int8ActScratch {
    pub(super) q: CudaSlice<i8>,
    pub(super) scale: CudaSlice<f32>,
}

impl Int8ActScratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            q: stream.alloc_zeros::<i8>(max_elems.max(1))?,
            scale: stream.alloc_zeros::<f32>(max_rows.max(1))?,
        })
    }
}

/// Combined BF16 / FP8 / INT8 / NVFP4 dense dispatcher.
#[derive(Debug)]
pub(crate) struct DenseLinear {
    pub(super) linear: Linear,
    pub(super) linear_fp8: LinearFp8,
    pub(super) linear_nvfp4: LinearNvfp4,
    pub(super) nvfp4_scratch: Mutex<Option<Nvfp4Rows>>,
    pub(super) int8_scratch: Mutex<Option<Int8ActScratch>>,
    pub(super) rows: LinearRows,
    pub(super) cublaslt: Option<CublasLt>,
}

impl DenseLinear {
    pub(crate) fn load_with(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        cubins: &Cubins<'_>,
    ) -> anyhow::Result<Self> {
        let cublaslt = if CublasLt::should_use() {
            Some(CublasLt::new(stream)?)
        } else {
            None
        };
        Ok(Self {
            linear: Linear::load_with(ctx, cubins)?,
            linear_fp8: LinearFp8::load_with(ctx, cubins)?,
            linear_nvfp4: LinearNvfp4::load_with(ctx, cubins)?,
            nvfp4_scratch: Mutex::new(None),
            int8_scratch: Mutex::new(None),
            rows: LinearRows::load_with(ctx, cubins)?,
            cublaslt,
        })
    }

    pub(crate) fn reserve_nvfp4_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<()> {
        let mut guard = self
            .nvfp4_scratch
            .lock()
            .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
        *guard = Some(Nvfp4Rows::new_dynamic(stream, max_rows, max_elems)?);
        Ok(())
    }

    pub(crate) fn reserve_int8_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_elems: usize,
    ) -> anyhow::Result<()> {
        let mut guard = self
            .int8_scratch
            .lock()
            .map_err(|e| anyhow::anyhow!("int8_scratch lock poisoned: {e}"))?;
        *guard = Some(Int8ActScratch::new(stream, max_rows, max_elems)?);
        Ok(())
    }

    pub(crate) fn reserve_cublaslt_scratch(
        &self,
        stream: &Arc<CudaStream>,
        max_rows: usize,
        max_k: usize,
        max_out_elems: usize,
    ) -> anyhow::Result<()> {
        if let Some(lt) = &self.cublaslt {
            lt.reserve_fp8_scratch(stream, max_rows * max_k, max_rows, max_out_elems)?;
        }
        Ok(())
    }

    pub(crate) fn gemm_bf16(
        &self,
        stream: &CudaStream,
        products: &mut [Bf16Proj<'_>],
        m: usize,
    ) -> anyhow::Result<()> {
        if let Some(lt) = &self.cublaslt {
            for p in products.iter_mut() {
                let k = p.x.len() / m;
                let n = p.out.len() / m;
                lt.gemm_bf16(stream, &p.w, &p.x, &mut p.out, m, n, k)?;
            }
            return Ok(());
        }
        if m == 1 {
            // Keep tiny k=2048 BF16 projections (router + shared_gate <= 257, GDN a/b = 64) on
            // `LinearRows` so `m == 1` is bit-identical to `m == 2..=8` in `--fp8-dense` parity,
            // without altering BF16 HC down (`k = 8192`).
            let total_out: usize = products.iter().map(|p| p.out.len()).sum();
            if total_out <= 260
                && !products.is_empty()
                && products[0].x.len() == 2048
                && self.rows.supports(2048)
            {
                let mut rps: Vec<RowsProduct<'_>> = products
                    .iter_mut()
                    .map(|p| RowsProduct::bf16(&p.w, &p.x, &mut p.out))
                    .collect();
                return self.rows.run(stream, &mut rps, 1, Start::Early);
            }
            let mut gemvs: Vec<Gemv<'_, bf16>> = products
                .iter_mut()
                .map(|p| Gemv::new(&p.w, &p.x, &mut p.out))
                .collect();
            return self.linear.gemv_bf16(stream, &mut gemvs, Start::Early);
        }
        if (2..=32).contains(&m)
            && !products.is_empty()
            && products[0].x.len().is_multiple_of(m)
            && self.rows.supports(products[0].x.len() / m)
        {
            let mut rps: Vec<RowsProduct<'_>> = products
                .iter_mut()
                .map(|p| RowsProduct::bf16(&p.w, &p.x, &mut p.out))
                .collect();
            return self.rows.run(stream, &mut rps, m, Start::Early);
        }
        let mut gemms: Vec<Gemm<'_, bf16>> = products
            .iter_mut()
            .map(|p| Gemm::new(&p.w, &p.x, &mut p.out))
            .collect();
        self.linear.gemm_bf16(stream, &mut gemms, m)
    }

    /// Runs a homogeneous batch of BF16, FP8, or NVFP4 projections sharing `k` and `m`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches BF16, FP8, and NVFP4 linear paths across row shapes"
    )]
    pub(crate) fn run(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        products: &mut [DenseProj<'_>],
        m: usize,
        fp8_scratch: &mut Fp8Rows,
    ) -> anyhow::Result<()> {
        if products.is_empty() {
            return Ok(());
        }
        // Handle heterogeneous BF16 + FP8 batches (e.g. QSA `q_proj` in FP8 with `k/v/idx_qk`
        // kept in BF16 under `Qwen4DensePrecision::Fp8KeepSensitive`) without duplicating call
        // sites. The common homogeneous case skips allocation completely.
        let first_fp8 = products[0].w.is_fp8();
        let first_int8 = products[0].w.is_int8();
        let first_nvfp4 = products[0].w.is_nvfp4();
        let homogeneous = products.iter().all(|p| {
            p.w.is_fp8() == first_fp8
                && p.w.is_int8() == first_int8
                && p.w.is_nvfp4() == first_nvfp4
        });
        if !homogeneous {
            let mut bf16s = Vec::new();
            let mut fp8s = Vec::new();
            let mut int8s = Vec::new();
            let mut nvfp4s = Vec::new();
            for p in products.iter_mut() {
                let x = p.x.slice(..);
                let out = p.out.slice_mut(..);
                match p.w {
                    Qwen4DenseMatrix::Bf16 { w, .. } => bf16s.push(Bf16Proj {
                        w: w.view(),
                        x,
                        out,
                    }),
                    Qwen4DenseMatrix::Fp8(_) => fp8s.push(DenseProj { w: p.w, x, out }),
                    Qwen4DenseMatrix::Int8(_) => int8s.push(DenseProj { w: p.w, x, out }),
                    Qwen4DenseMatrix::Nvfp4(_) => nvfp4s.push(DenseProj { w: p.w, x, out }),
                }
            }
            if !nvfp4s.is_empty() {
                self.run(stream, ops, &mut nvfp4s, m, fp8_scratch)?;
            }
            if !int8s.is_empty() {
                self.run(stream, ops, &mut int8s, m, fp8_scratch)?;
            }
            if !fp8s.is_empty() {
                self.run(stream, ops, &mut fp8s, m, fp8_scratch)?;
            }
            if !bf16s.is_empty() {
                self.gemm_bf16(stream, &mut bf16s, m)?;
            }
            return Ok(());
        }
        if first_int8 {
            let k = products[0].w.k();
            let shared_x_ptr = products[0].x.device_ptr(stream).0;
            let same_x = products
                .iter()
                .all(|p| p.x.device_ptr(stream).0 == shared_x_ptr && p.x.len() >= m * k);
            if m == 1 && k.is_multiple_of(16) && k <= 8192 {
                if same_x && products.len() <= 4 {
                    let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        segs[i] = (
                            im.q.device_ptr(stream).0,
                            im.scale.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            im.rows,
                        );
                    }
                    // SAFETY: segment buffers match `[im.rows, k]` INT8 weights, `[im.rows]`
                    // scales, `[im.rows]` BF16 outputs, and `[k]` BF16 input on `stream`.
                    return unsafe {
                        self.linear.int8_gemv_1row(
                            stream,
                            &segs[..products.len()],
                            shared_x_ptr,
                            k,
                            Start::Early,
                        )
                    };
                }
                for p in products.iter_mut() {
                    let Qwen4DenseMatrix::Int8(im) = p.w else {
                        unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                    };
                    let seg = [(
                        im.q.device_ptr(stream).0,
                        im.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        im.rows,
                    )];
                    // SAFETY: single segment matches `[im.rows, k]` INT8 weight and `[k]` BF16 input.
                    unsafe {
                        self.linear.int8_gemv_1row(
                            stream,
                            &seg,
                            p.x.device_ptr(stream).0,
                            k,
                            Start::Early,
                        )?;
                    }
                }
                return Ok(());
            }

            let mut guard = self
                .int8_scratch
                .lock()
                .map_err(|e| anyhow::anyhow!("int8_scratch lock poisoned: {e}"))?;
            let need_elems = m * k;
            let needs_alloc = match guard.as_ref() {
                None => true,
                Some(s) => s.q.len() < need_elems || s.scale.len() < m,
            };
            if needs_alloc {
                *guard = Some(Int8ActScratch::new(
                    stream,
                    m.max(2048),
                    need_elems.max(2048 * 8192),
                )?);
            }
            let scratch = guard.as_mut().expect("int8_scratch initialized");
            if same_x {
                self.linear.int8_quantize_rows(
                    stream,
                    &products[0].x,
                    &mut scratch.q,
                    &mut scratch.scale,
                    m,
                    k,
                )?;
                if m >= 16 && k.is_multiple_of(64) {
                    for p in products.iter_mut() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        self.linear.int8_gemm_tc(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &im.q,
                            &im.scale,
                            &mut p.out,
                            m,
                            im.rows,
                            k,
                        )?;
                    }
                    return Ok(());
                }
                if m > 32 && k.is_multiple_of(32) {
                    for p in products.iter_mut() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        ops.gemm_int8_tc(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &im.q,
                            &im.scale,
                            &mut p.out,
                            m,
                            im.rows,
                            k,
                        )?;
                    }
                    return Ok(());
                }
                if products.len() <= 4 && k.is_multiple_of(16) {
                    let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Int8(im) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                        };
                        segs[i] = (
                            im.q.device_ptr(stream).0,
                            im.scale.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            im.rows,
                        );
                    }
                    // SAFETY: segment buffers match `[im.rows, k]` INT8 weights and `[m, im.rows]` outputs.
                    return unsafe {
                        self.linear.int8_rows_dp4a(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &segs[..products.len()],
                            m,
                            k,
                            Start::Early,
                        )
                    };
                }
            }
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Int8(im) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous INT8 batch");
                };
                if !same_x {
                    self.linear.int8_quantize_rows(
                        stream,
                        &p.x,
                        &mut scratch.q,
                        &mut scratch.scale,
                        m,
                        k,
                    )?;
                }
                if m >= 16 && k.is_multiple_of(64) {
                    self.linear.int8_gemm_tc(
                        stream,
                        &scratch.q,
                        &scratch.scale,
                        &im.q,
                        &im.scale,
                        &mut p.out,
                        m,
                        im.rows,
                        k,
                    )?;
                } else if m > 32 && k.is_multiple_of(32) {
                    ops.gemm_int8_tc(
                        stream,
                        &scratch.q,
                        &scratch.scale,
                        &im.q,
                        &im.scale,
                        &mut p.out,
                        m,
                        im.rows,
                        k,
                    )?;
                } else {
                    let seg = [(
                        im.q.device_ptr(stream).0,
                        im.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        im.rows,
                    )];
                    // SAFETY: single segment matches `[im.rows, k]` INT8 weight and `[m, im.rows]` output.
                    unsafe {
                        self.linear.int8_rows_dp4a(
                            stream,
                            &scratch.q,
                            &scratch.scale,
                            &seg,
                            m,
                            k,
                            Start::Early,
                        )?;
                    }
                }
            }
            return Ok(());
        }
        if first_nvfp4 {
            let k = products[0].w.k();
            // For prompt prefill (`m >= 256`) or batched decode (`m >= 64 && ctas >= 16`,
            // using deterministic Split-K NVFP4 TC for narrow-N shapes like `out_proj`/`o_proj`
            // `N = 2048`), dispatch each qualifying projection to native Blackwell `mxf4nvf4` /
            // Ada FP8 Tensor Core GEMM (1x weight read), while keeping narrow `N <= 512`
            // projections (e.g. QSA `k_proj`/`v_proj`) on `linear_nvfp4_mma_rows` without demoting
            // wide siblings like `q_proj` (`N = 8192`).
            let proj_wants_tc = |p: &DenseProj<'_>| {
                p.w.rows().is_multiple_of(32)
                    && (m >= 256 || (m >= 64 && m.div_ceil(64) * p.w.rows().div_ceil(128) >= 16))
            };
            let any_tc = k.is_multiple_of(128) && products.iter().any(proj_wants_tc);
            if any_tc {
                let mut guard = self
                    .nvfp4_scratch
                    .lock()
                    .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
                if let Some(scratch) = guard.as_mut() {
                    let shared_x_ptr = products[0].x.device_ptr(stream).0;
                    let same_x = products
                        .iter()
                        .all(|p| p.x.device_ptr(stream).0 == shared_x_ptr && p.x.len() >= m * k);
                    if same_x {
                        // SAFETY: `products[0].x` holds at least `m * k` valid BF16 elements on `stream`.
                        unsafe {
                            self.linear_nvfp4.quantize_acts_raw(
                                stream,
                                shared_x_ptr,
                                m,
                                k,
                                scratch,
                            )?;
                        }
                    }
                    let mut narrow_segs = [(0u64, 0u64, 0u64, 0u64, 0usize); 4];
                    let mut narrow_cnt = 0usize;
                    let mut narrow_total_n = 0usize;
                    let mut narrow_fallback_idxs = [0usize; 4];
                    let mut narrow_fallback_cnt = 0usize;
                    let can_mma_rows = same_x
                        && products.len() <= 4
                        && matches!(k, 256 | 512 | 2048 | 4096 | 8192);
                    for (idx, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        if proj_wants_tc(p) {
                            if !same_x {
                                let proj_x_ptr = p.x.device_ptr(stream).0;
                                // SAFETY: `p.x` holds at least `m * k` valid BF16 elements on `stream`.
                                unsafe {
                                    self.linear_nvfp4
                                        .quantize_acts_raw(stream, proj_x_ptr, m, k, scratch)?;
                                }
                            }
                            let (weight_ptr, _) = nv.w.device_ptr(stream);
                            let (scale_ptr, _) = nv.s.device_ptr(stream);
                            let (outer_ptr, _) = nv.s2.device_ptr(stream);
                            let (out_ptr, _) = p.out.device_ptr_mut(stream);
                            // SAFETY: `nv` buffers match `[nv.rows, nv.k]` NVFP4 layout and `p.out` holds `m * nv.rows` BF16.
                            unsafe {
                                self.linear_nvfp4.gemm_raw_quantized(
                                    stream, weight_ptr, scale_ptr, outer_ptr, scratch, out_ptr, m,
                                    nv.rows, nv.rows, k,
                                )?;
                            }
                        } else if can_mma_rows && narrow_total_n + nv.rows <= 36_864 {
                            narrow_segs[narrow_cnt] = (
                                nv.w.device_ptr(stream).0,
                                nv.s.device_ptr(stream).0,
                                nv.s2.device_ptr(stream).0,
                                p.out.device_ptr_mut(stream).0,
                                nv.rows,
                            );
                            narrow_cnt += 1;
                            narrow_total_n += nv.rows;
                        } else {
                            narrow_fallback_idxs[narrow_fallback_cnt] = idx;
                            narrow_fallback_cnt += 1;
                        }
                    }
                    drop(guard);
                    if narrow_cnt > 0 {
                        ops.linear_nvfp4_mma_rows(
                            stream,
                            &narrow_segs[..narrow_cnt],
                            shared_x_ptr,
                            m,
                            k,
                        )?;
                    }
                    for &idx in &narrow_fallback_idxs[..narrow_fallback_cnt] {
                        let p = &mut products[idx];
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        ops.lm_head_nvfp4_rows(
                            stream, &nv.w, &nv.s, &nv.s2, &p.x, &mut p.out, m, nv.rows, nv.k,
                        )?;
                    }
                    return Ok(());
                }
            }
            if products.len() <= 4 && matches!(k, 256 | 512 | 2048 | 4096 | 8192) {
                let x_ptr = products[0].x.device_ptr(stream).0;
                let same_x = products
                    .iter()
                    .all(|p| p.x.device_ptr(stream).0 == x_ptr && p.x.len() >= m * k);
                let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
                if same_x && total_n <= 36_864 {
                    let mut segs = [(0u64, 0u64, 0u64, 0u64, 0usize); 4];
                    for (i, p) in products.iter_mut().enumerate() {
                        let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                            unreachable!("DenseLinear::run requires homogeneous NVFP4 batch");
                        };
                        segs[i] = (
                            nv.w.device_ptr(stream).0,
                            nv.s.device_ptr(stream).0,
                            nv.s2.device_ptr(stream).0,
                            p.out.device_ptr_mut(stream).0,
                            nv.rows,
                        );
                    }
                    return ops.linear_nvfp4_mma_rows(stream, &segs[..products.len()], x_ptr, m, k);
                }
            }
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Nvfp4(nv) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8/NVFP4 batch");
                };
                ops.lm_head_nvfp4_rows(
                    stream, &nv.w, &nv.s, &nv.s2, &p.x, &mut p.out, m, nv.rows, nv.k,
                )?;
            }
            return Ok(());
        }
        let is_fp8 = products[0].w.is_fp8();
        let k = products[0].w.k();
        if !is_fp8 {
            let mut bf16s: Vec<Bf16Proj<'_>> = products
                .iter_mut()
                .map(|p| match p.w {
                    Qwen4DenseMatrix::Bf16 { w, .. } => Bf16Proj::new(w, &p.x, &mut p.out),
                    Qwen4DenseMatrix::Fp8(_)
                    | Qwen4DenseMatrix::Int8(_)
                    | Qwen4DenseMatrix::Nvfp4(_) => {
                        unreachable!(
                            "DenseLinear::run requires homogeneous BF16/FP8/INT8/NVFP4 batch"
                        )
                    }
                })
                .collect();
            return self.gemm_bf16(stream, &mut bf16s, m);
        }

        if let Some(lt) = &self.cublaslt
            && lt.supports_fp8()
            && k.is_multiple_of(16)
            && products.iter().all(|p| p.w.rows().is_multiple_of(16))
        {
            let mut raw = Self::as_fp8_raw_gemms(products);
            return lt.gemm_fp8_raw_batch(stream, ops, &mut raw, m);
        }

        if (1..=128).contains(&m) && products.len() <= 4 && matches!(k, 512 | 2048 | 4096) {
            let x_ptr = products[0].x.device_ptr(stream).0;
            let same_x = products
                .iter()
                .all(|p| p.x.device_ptr(stream).0 == x_ptr && p.x.len() >= m * k);
            let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
            // Route dense projections and compact draft heads (`total_n <= 36864`, `m <= 32`)
            // plus small L2-resident projections like MTP `fc_hidden` (`total_n <= 4096`, `m <= 128`)
            // to our evict-first PDL Tensor Core kernel (bit-exact `m=1 == m=2..=32` and avoids
            // MXFP8 quant overhead), keeping full 248K `lm_head` on `LinearRows` and wide `m > 32`
            // batched projections on native FP8 Tensor Core GEMM (`gemm_raw`).
            let use_warp_rows = if m <= 32 {
                total_n <= 36_864
            } else {
                total_n <= 4096
            };
            if same_x && use_warp_rows {
                let mut segs = [(0u64, 0u64, 0u64, 0usize); 4];
                for (i, p) in products.iter_mut().enumerate() {
                    let Qwen4DenseMatrix::Fp8(f) = p.w else {
                        unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch");
                    };
                    segs[i] = (
                        f.q.device_ptr(stream).0,
                        f.scale.device_ptr(stream).0,
                        p.out.device_ptr_mut(stream).0,
                        f.rows,
                    );
                }
                return ops.linear_fp8_warp_rows(stream, &segs[..products.len()], x_ptr, m, k);
            }
        }

        let total_n: usize = products.iter().map(|p| p.w.rows()).sum();
        if ((1..=16).contains(&m) || ((1..=32).contains(&m) && total_n > 36_864))
            && self.rows.supports(k)
        {
            let mut rps: Vec<RowsProduct<'_>> = products
                .iter_mut()
                .map(|p| match p.w {
                    Qwen4DenseMatrix::Fp8(f) => RowsProduct::fp8_raw(
                        f.q.slice(..),
                        f.scale.slice(..),
                        f.rows,
                        f.k,
                        &p.x,
                        &mut p.out,
                    ),
                    Qwen4DenseMatrix::Bf16 { .. }
                    | Qwen4DenseMatrix::Int8(_)
                    | Qwen4DenseMatrix::Nvfp4(_) => {
                        unreachable!(
                            "DenseLinear::run requires homogeneous BF16/FP8/INT8/NVFP4 batch"
                        )
                    }
                })
                .collect();
            return self.rows.run(stream, &mut rps, m, Start::Early);
        }

        if m <= 32 && !self.rows.supports(k) {
            for p in products.iter_mut() {
                let Qwen4DenseMatrix::Fp8(f) = p.w else {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch");
                };
                let mut r0 = 0usize;
                while r0 < m {
                    let sub = (m - r0).min(8);
                    let x_sub = p.x.slice(r0 * f.k..(r0 + sub) * f.k);
                    let mut out_sub = p.out.slice_mut(r0 * f.rows..(r0 + sub) * f.rows);
                    ops.gemv_fp8_rows(
                        stream,
                        &f.q,
                        &f.scale,
                        &x_sub,
                        &mut out_sub,
                        sub,
                        f.rows,
                        f.k,
                    )?;
                    r0 += sub;
                }
            }
            return Ok(());
        }

        // Prefill (`m > 32`) or non-LinearRows `k` (`m > 8`): native Ada/Blackwell FP8 Tensor Cores.
        let mut raw = Self::as_fp8_raw_gemms(products);
        self.linear_fp8.gemm_raw(stream, &mut raw, m, fp8_scratch)
    }

    /// Whether pre-quantized FP8/MXFP8 epilogues can feed `linear_fp8.gemm_raw_quantized` directly.
    #[must_use]
    pub(crate) fn supports_mxfp8_prequant(&self) -> bool {
        self.cublaslt.is_none()
    }

    /// Runs a single prefill FP8 projection (`m > 32`) directly from pre-quantized MXFP8
    /// activations already written at offset 0 of `fp8_scratch`.
    pub(crate) fn run_quantized(
        &self,
        stream: &Arc<CudaStream>,
        weight: &Qwen4DenseMatrix,
        out: &mut CudaViewMut<'_, bf16>,
        m: usize,
        fp8_scratch: &Fp8Rows,
    ) -> anyhow::Result<()> {
        let Qwen4DenseMatrix::Fp8(f) = weight else {
            anyhow::bail!("run_quantized requires an FP8 dense weight");
        };
        let mut raw = [Fp8RawGemmQuantized {
            values: f.q.slice(..),
            scales: f.scale.slice(..),
            rows: f.rows,
            k: f.k,
            x_offset: 0,
            out: out.slice_mut(..),
        }];
        self.linear_fp8
            .gemm_raw_quantized(stream, &mut raw, m, fp8_scratch)
    }

    /// Runs a fused LM-head projection + tile-argmax + partial reduction directly into
    /// `out_ids[m]` without materializing `[m, vocab]` logits in DRAM. Returns `Ok(true)` if
    /// the fused path ran, or `Ok(false)` when `lm_head` shape/backend requires the standard
    /// logits + argmax fallback.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "takes LM-head weight, input, partial buffers, and output token IDs across NVFP4/FP8/BF16 paths"
    )]
    pub(crate) fn lm_head_argmax(
        &self,
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        m: usize,
    ) -> anyhow::Result<bool> {
        if let Qwen4DenseMatrix::Int8(im) = lm_head {
            if m == 1 && im.k == 2048 {
                let tiles = self.linear.int8_lm_head_argmax_1row(
                    stream,
                    &im.q,
                    &im.scale,
                    x,
                    partial_vals,
                    partial_idxs,
                    im.rows,
                    Start::Early,
                )?;
                ops.argmax_partials(stream, partial_vals, partial_idxs, out_ids, 1, tiles, tiles)?;
                return Ok(true);
            }
            return Ok(false);
        }
        if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head {
            if nv.k == 2048 {
                if m == 1 {
                    ops.lm_head_nvfp4_argmax_1row(
                        stream,
                        &nv.w,
                        &nv.s,
                        &nv.s2,
                        x,
                        partial_vals,
                        partial_idxs,
                        out_ids,
                        nv.rows,
                    )?;
                    return Ok(true);
                }
                if m >= 48 && nv.rows.is_multiple_of(32) {
                    let mut guard = self
                        .nvfp4_scratch
                        .lock()
                        .map_err(|e| anyhow::anyhow!("nvfp4_scratch lock poisoned: {e}"))?;
                    if let Some(scratch) = guard.as_mut() {
                        let (weight_ptr, _) = nv.w.device_ptr(stream);
                        let (scale_ptr, _) = nv.s.device_ptr(stream);
                        let (outer_ptr, _) = nv.s2.device_ptr(stream);
                        // SAFETY: `nv` holds `[nv.rows, nv.k]` NVFP4 weights; partials sized by caller.
                        let tiles_n = unsafe {
                            self.linear_nvfp4.gemm_argmax_raw(
                                stream,
                                weight_ptr,
                                scale_ptr,
                                outer_ptr,
                                x,
                                nv.rows,
                                nv.k,
                                scratch,
                                partial_vals,
                                partial_idxs,
                                m,
                            )?
                        };
                        ops.argmax_partials(
                            stream,
                            partial_vals,
                            partial_idxs,
                            out_ids,
                            m,
                            tiles_n,
                            tiles_n,
                        )?;
                        return Ok(true);
                    }
                }
                if (2..=64).contains(&m) {
                    ops.lm_head_nvfp4_argmax_rows(
                        stream,
                        &nv.w,
                        &nv.s,
                        &nv.s2,
                        x,
                        partial_vals,
                        partial_idxs,
                        out_ids,
                        m,
                        nv.rows,
                    )?;
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.cublaslt.is_some() || !(1..=32).contains(&m) || lm_head.k() != 2048 {
            return Ok(false);
        }
        let vocab = lm_head.rows();
        let weight = match lm_head {
            Qwen4DenseMatrix::Bf16 { w, .. } => RowsWeight::Bf16(w.slice(..)),
            Qwen4DenseMatrix::Fp8(f) => RowsWeight::Fp8Raw {
                values: f.q.slice(..),
                scales: f.scale.slice(..),
                rows: f.rows,
                k: f.k,
            },
            Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => unreachable!("handled above"),
        };
        let stride = self.rows.run_argmax(
            stream,
            &weight,
            x,
            vocab,
            partial_vals,
            partial_idxs,
            m,
            Start::Early,
        )?;
        ops.argmax_partials(
            stream,
            partial_vals,
            partial_idxs,
            out_ids,
            m,
            stride,
            stride,
        )?;
        Ok(true)
    }

    pub(super) fn as_fp8_raw_gemms<'b>(products: &'b mut [DenseProj<'_>]) -> Vec<Fp8RawGemm<'b>> {
        products
            .iter_mut()
            .map(|p| match p.w {
                Qwen4DenseMatrix::Fp8(f) => Fp8RawGemm {
                    values: f.q.slice(..),
                    scales: f.scale.slice(..),
                    rows: f.rows,
                    k: f.k,
                    x: p.x.slice(..),
                    out: p.out.slice_mut(..),
                },
                Qwen4DenseMatrix::Bf16 { .. }
                | Qwen4DenseMatrix::Int8(_)
                | Qwen4DenseMatrix::Nvfp4(_) => {
                    unreachable!("DenseLinear::run requires homogeneous BF16/FP8 batch")
                }
            })
            .collect()
    }
}

/// Fixed-address pinned staging buffer for SSD-backed `mmap` PLE gather (`<= 5–10 MiB`),
/// allowing CPU-gathered rows from unpinned OS page-cache `mmap` shards to feed directly into
/// captured CUDA graphs with zero pinned RAM for the 19.1 GiB PLE table.
#[derive(Debug)]
pub(super) enum PleStage {
    Fp8(HostMapped<u8>),
    Bf16(HostMapped<bf16>),
}

impl PleStage {
    pub(super) fn for_weights(
        stream: &Arc<CudaStream>,
        weights: &Qwen4Weights,
        max_rows: usize,
        ple_dim: usize,
    ) -> anyhow::Result<Option<Self>> {
        let total = max_rows * ple_dim;
        for lw in &weights.layers {
            if let Some(ple) = &lw.ple {
                match &ple.ngram_table {
                    PleNgramTable::MmapFp8 { .. } => {
                        return Ok(Some(Self::Fp8(HostMapped::alloc_zeros(stream, total)?)));
                    }
                    PleNgramTable::MmapBf16 { .. }
                    | PleNgramTable::MmapHint4XL { .. }
                    | PleNgramTable::MmapNvfp4 { .. } => {
                        return Ok(Some(Self::Bf16(HostMapped::alloc_zeros(stream, total)?)));
                    }
                    PleNgramTable::Fp8 { .. } | PleNgramTable::Bf16 { .. } => {}
                }
            }
        }
        Ok(None)
    }

    pub(super) fn as_bytes_mut(&mut self) -> anyhow::Result<&mut [u8]> {
        match self {
            Self::Fp8(buf) => buf.as_host_mut_slice(),
            Self::Bf16(buf) => {
                let slice = buf.as_host_mut_slice()?;
                let len = std::mem::size_of_val(slice);
                // SAFETY: `bf16` is `#[repr(transparent)]` over `u16` (2 initialized bytes, no
                // padding); mutably borrowing its backing bytes while `slice` is exclusively
                // borrowed is valid on little-endian targets where checkpoint bytes match `bf16`.
                Ok(unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), len) })
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches PLE gather across pinned HostMapped and staged SSD-mmap tables"
)]
pub(super) fn run_ple_gather(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    table: &PleNgramTable,
    stage: Option<&PleStage>,
    token_ids: &impl DeviceIn<u32>,
    token_hist: &mut CudaSlice<i64>,
    multipliers: &CudaSlice<i64>,
    head_vocab_sizes: &CudaSlice<i64>,
    head_offsets: &CudaSlice<i64>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    heads_per_ngram: usize,
    ple_head_dim: usize,
    eos_id: i64,
) -> anyhow::Result<()> {
    match table {
        PleNgramTable::Fp8 { data, weight_scale } => ops.ple_gather_fp8(
            stream,
            data.slice(),
            *weight_scale,
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::Bf16 { data } => ops.ple_gather_bf16(
            stream,
            data.slice(),
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::MmapFp8 { weight_scale, .. } => {
            let Some(PleStage::Fp8(buf)) = stage else {
                bail!("missing FP8 PLE staging buffer for mmap PLE table");
            };
            ops.ple_dequant_staged_fp8(
                stream,
                buf.slice(),
                *weight_scale,
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
        PleNgramTable::MmapBf16 { .. }
        | PleNgramTable::MmapHint4XL { .. }
        | PleNgramTable::MmapNvfp4 { .. } => {
            let Some(PleStage::Bf16(buf)) = stage else {
                bail!("missing BF16 PLE staging buffer for mmap PLE table");
            };
            ops.ple_copy_staged_bf16(
                stream,
                buf.slice(),
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches read-only PLE gather across pinned HostMapped and staged SSD-mmap tables"
)]
pub(super) fn run_ple_gather_readonly(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    table: &PleNgramTable,
    stage: Option<&PleStage>,
    token_ids: &impl DeviceIn<u32>,
    token_hist: &CudaSlice<i64>,
    multipliers: &CudaSlice<i64>,
    head_vocab_sizes: &CudaSlice<i64>,
    head_offsets: &CudaSlice<i64>,
    out: &mut impl DeviceOut<bf16>,
    branch_parent_ptr: Option<&CudaSlice<i32>>,
    rows: usize,
    heads_per_ngram: usize,
    ple_head_dim: usize,
    eos_id: i64,
) -> anyhow::Result<()> {
    match table {
        PleNgramTable::Fp8 { data, weight_scale } => ops.ple_gather_fp8_readonly(
            stream,
            data.slice(),
            *weight_scale,
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            branch_parent_ptr,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::Bf16 { data } => ops.ple_gather_bf16_readonly(
            stream,
            data.slice(),
            token_ids,
            token_hist,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            out,
            branch_parent_ptr,
            rows,
            heads_per_ngram,
            ple_head_dim,
            eos_id,
        ),
        PleNgramTable::MmapFp8 { weight_scale, .. } => {
            let Some(PleStage::Fp8(buf)) = stage else {
                bail!("missing FP8 PLE staging buffer for mmap PLE table");
            };
            ops.ple_dequant_staged_fp8(
                stream,
                buf.slice(),
                *weight_scale,
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
        PleNgramTable::MmapBf16 { .. }
        | PleNgramTable::MmapHint4XL { .. }
        | PleNgramTable::MmapNvfp4 { .. } => {
            let Some(PleStage::Bf16(buf)) = stage else {
                bail!("missing BF16 PLE staging buffer for mmap PLE table");
            };
            ops.ple_copy_staged_bf16(
                stream,
                buf.slice(),
                out,
                rows * 2 * heads_per_ngram * ple_head_dim,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatches routed MoE experts across CPU AVX-512 offload, NVFP4, FP8-b128, and BF16"
)]
pub(super) fn run_routed_experts(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    routed: &Qwen4RoutedExperts,
    layer_idx: usize,
    cpu_moe: Option<&mut CpuMoeRuntime>,
    x: &impl DeviceIn<bf16>,
    topk_ids: &CudaSlice<i32>,
    topk_weights: &CudaSlice<f32>,
    mid: &mut CudaSlice<bf16>,
    group_scratch: &mut Qwen4ExpertGroupScratch,
    shared_out: &impl DeviceIn<bf16>,
    shared_gate: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    top_k: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
    shared_ready: Option<&CudaEvent>,
) -> anyhow::Result<()> {
    if rows == 1
        && let Some(cpu) = cpu_moe
        && cpu.is_layer_enabled(layer_idx)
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
        } = routed
    {
        let cpu_k = cpu.cpu_slots().min(top_k);
        let gpu_k = top_k - cpu_k;
        {
            let (seq_counter, doorbell) = cpu.seq_and_doorbell_mut();
            ops.cpu_moe_doorbell_send(
                stream,
                x,
                topk_ids,
                topk_weights,
                seq_counter,
                doorbell,
                layer_idx,
                gpu_k,
                cpu_k,
                inter,
                hidden,
            )?;
        }
        if gpu_k > 0 {
            ops.experts_nvfp4_with_wait(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_w.slice(),
                gate_s.slice(),
                gate_s2,
                up_w.slice(),
                up_s.slice(),
                up_s2,
                down_w.slice(),
                down_s.slice(),
                down_s2,
                mid,
                shared_out,
                shared_gate,
                out,
                1,
                gpu_k,
                inter,
                hidden,
                shared_ready,
            )?;
        } else if let Some(ev) = shared_ready {
            stream.wait(ev)?;
        }
        ops.cpu_moe_wait_combine(
            stream,
            cpu.seq_counter(),
            cpu.doorbell_device(),
            shared_out,
            shared_gate,
            out,
            hidden,
            gpu_k > 0,
        )?;
        return Ok(());
    }
    match routed {
        Qwen4RoutedExperts::Nvfp4 {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_nvfp4_grouped_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                    shared_ready,
                )
            } else {
                ops.experts_nvfp4_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s.slice(),
                    down_s2,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4RoutedExperts::Nvfp4GateUpFp8Down {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                if let Some(ev) = shared_ready {
                    stream.wait(ev)?;
                }
                ops.experts_nvfp4_gate_up_fp8_b128_down_grouped(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                )
            } else {
                ops.experts_nvfp4_gate_up_fp8_b128_down_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s.slice(),
                    gate_s2,
                    up_w.slice(),
                    up_s.slice(),
                    up_s2,
                    down_w.slice(),
                    down_s,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4RoutedExperts::Fp8Block128 {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_fp8_b128_grouped(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s,
                    up_w.slice(),
                    up_s,
                    down_w.slice(),
                    down_s,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                )
            } else {
                ops.experts_fp8_b128(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w.slice(),
                    gate_s,
                    up_w.slice(),
                    up_s,
                    down_w.slice(),
                    down_s,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                )
            }
        }
        Qwen4RoutedExperts::Bf16 { gate_up_w, down_w } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.experts_bf16(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_up_w.slice(),
                down_w.slice(),
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
        Qwen4RoutedExperts::Hint4 {
            variant,
            gate_up_w,
            gate_up_sel,
            gate_up_s,
            down_w,
            down_sel,
            down_s,
        } => ops.experts_hint4_with_wait(
            stream,
            *variant,
            x,
            topk_ids,
            topk_weights,
            gate_up_w.slice(),
            gate_up_sel.slice(),
            gate_up_s,
            down_w.slice(),
            down_sel.slice(),
            down_s,
            mid,
            group_scratch,
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
            shared_ready,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatches MTP routed experts across NVFP4, per-row FP8, and block-128 FP8"
)]
pub(super) fn run_mtp_routed_experts(
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    routed: &Qwen4MtpRoutedExperts,
    x: &impl DeviceIn<bf16>,
    topk_ids: &CudaSlice<i32>,
    topk_weights: &CudaSlice<f32>,
    mid: &mut CudaSlice<bf16>,
    group_scratch: &mut Qwen4ExpertGroupScratch,
    shared_out: &impl DeviceIn<bf16>,
    shared_gate: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    top_k: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
    shared_ready: Option<&CudaEvent>,
) -> anyhow::Result<()> {
    match routed {
        Qwen4MtpRoutedExperts::Nvfp4 {
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
        } => {
            if rows > 8 && inter.is_multiple_of(64) && hidden.is_multiple_of(64) {
                ops.experts_nvfp4_grouped_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                    mid,
                    group_scratch,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    num_experts,
                    inter,
                    hidden,
                    shared_ready,
                )
            } else {
                ops.experts_nvfp4_with_wait(
                    stream,
                    x,
                    topk_ids,
                    topk_weights,
                    gate_w,
                    gate_s,
                    gate_s2,
                    up_w,
                    up_s,
                    up_s2,
                    down_w,
                    down_s,
                    down_s2,
                    mid,
                    shared_out,
                    shared_gate,
                    out,
                    rows,
                    top_k,
                    inter,
                    hidden,
                    shared_ready,
                )
            }
        }
        Qwen4MtpRoutedExperts::PerRowFp8 {
            gate_q,
            gate_s,
            up_q,
            up_s,
            down_q,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.mtp_experts_fp8(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_q,
                gate_s,
                up_q,
                up_s,
                down_q,
                down_s,
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
        Qwen4MtpRoutedExperts::Fp8Block128 {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
        } => {
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            ops.experts_fp8_b128(
                stream,
                x,
                topk_ids,
                topk_weights,
                gate_w,
                gate_s,
                up_w,
                up_s,
                down_w,
                down_s,
                mid,
                shared_out,
                shared_gate,
                out,
                rows,
                top_k,
                inter,
                hidden,
            )
        }
    }
}

/// Picks the throughput-optimal DMTP verify width `w` in `{2, 4, 6, 8}` (capped at `max_w`)
/// using MTP's exact full-vocab `T1` probability `t1_conf` and DMTP's per-step softmax
/// confidences `tail_conf`.
pub(super) fn choose_dmtp_verify_width(max_w: usize, t1_conf: f32, tail_conf: &[f32]) -> usize {
    // Steady-state DMTP round times (ms) for verify widths 1..=8 (ratios govern width choice and
    // follow Qwen 4's unique-expert growth curve across widths).
    const ROUND_MS: [f64; MAX_QWEN4_DFLASH2_DRAFT + 1] =
        [2.45, 3.85, 4.10, 4.33, 4.55, 4.75, 4.93, 5.10];

    let mut best_w = 2usize;
    let mut best_rate = f64::NEG_INFINITY;
    let mut survival = 1.0_f64;
    let mut expected_toks = 1.0_f64;

    for w in 2..=max_w {
        let p = if w == 2 {
            f64::from(t1_conf.clamp(0.0, 1.0))
        } else {
            f64::from(tail_conf.get(w - 3).copied().unwrap_or(0.0).clamp(0.0, 1.0))
        };
        survival *= p;
        expected_toks += survival;
        if w.is_multiple_of(2) || w == max_w {
            let rate = expected_toks / ROUND_MS[w - 1];
            if rate > best_rate {
                best_rate = rate;
                best_w = w;
            }
        }
    }
    best_w
}

pub(super) fn write_f32_le_slice(writer: &mut impl Write, data: &[f32]) -> anyhow::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` is plain 4-byte data with no padding; little-endian matches wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        writer.write_all(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    for &v in data {
        writer.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub(super) fn read_f32_le_slice(reader: &mut impl Read, dst: &mut [f32]) -> anyhow::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` is plain 4-byte data with no padding; little-endian matches wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(dst),
            )
        };
        reader.read_exact(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 4];
        for out in dst.iter_mut() {
            reader.read_exact(&mut buf)?;
            *out = f32::from_le_bytes(buf);
        }
    }
    Ok(())
}
