//! Quantized draft backbone layers, shortlist/fold LM heads, and linear projection dispatch.

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, CudaView, CudaViewMut};
use half::bf16;

use super::{
    Arch, CONTEXT_ROWS, DraftOptions, FIRST_SPECIAL, SHORTLIST_ROWS, Scratch,
    validate_context_rows, validate_shortlist_rows,
};
use crate::{
    gpu::{PinnedBuf, sync_event},
    ops::{
        draft::{
            ArgmaxPartials, BLOCK, DraftKernels, F8_MAX_PRODUCTS, FoldRows, Fp8Product, Fp8Rows,
            LogitBounds, StepRace,
        },
        linear::{Gemm, Linear, MAX_PRODUCTS, Start},
        linear_nvfp4::{LinearNvfp4, Nvfp4Matrix},
        linear_rows::{LinearRows, MAX_PRODUCTS as ROWS_MAX_PRODUCTS, RowsProduct},
    },
    weights::draft::{DraftWeights, HIDDEN, RANK, SharedWeights},
};

/// Borrowed reference to one quantized draft projection weight (FP8 or NVFP4).
#[derive(Clone, Copy)]
pub(super) enum QuantizedWeight<'a> {
    Fp8(&'a Fp8Rows),
    Nvfp4(&'a Nvfp4Matrix),
}

/// Owned quantized copy of DFlash 2's `fc` projection.
pub(super) enum QuantizedFc {
    Fp8(Fp8Rows),
    Nvfp4(Nvfp4Matrix),
}

impl QuantizedFc {
    pub(super) fn as_weight(&self) -> QuantizedWeight<'_> {
        match self {
            Self::Fp8(w) => QuantizedWeight::Fp8(w),
            Self::Nvfp4(w) => QuantizedWeight::Nvfp4(w),
        }
    }
}

/// Quantized copies of one layer's projections (FP8 or NVFP4). Only stock draft has `k_ctx`/`v_ctx`.
pub(super) struct QuantLayer<T> {
    pub(super) q: T,
    pub(super) k: T,
    pub(super) v: T,
    pub(super) o: T,
    pub(super) gate: T,
    pub(super) up: T,
    pub(super) down: T,
    pub(super) k_ctx: Option<T>,
    pub(super) v_ctx: Option<T>,
}

impl<T> QuantLayer<T> {
    pub(super) fn from_dflash2([q, k, v, o, gate, up, down]: [T; 7]) -> Self {
        Self {
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            k_ctx: None,
            v_ctx: None,
        }
    }

    fn as_layer<'a>(&'a self, wrap: fn(&'a T) -> QuantizedWeight<'a>) -> BackboneLayer<'a> {
        BackboneLayer {
            q: wrap(&self.q),
            k: wrap(&self.k),
            v: wrap(&self.v),
            o: wrap(&self.o),
            gate: wrap(&self.gate),
            up: wrap(&self.up),
            down: wrap(&self.down),
            k_ctx: self.k_ctx.as_ref().map(wrap),
            v_ctx: self.v_ctx.as_ref().map(wrap),
        }
    }
}

/// Borrowed quantized projections for one layer.
#[derive(Clone, Copy)]
pub(super) struct BackboneLayer<'a> {
    pub(super) q: QuantizedWeight<'a>,
    pub(super) k: QuantizedWeight<'a>,
    pub(super) v: QuantizedWeight<'a>,
    pub(super) o: QuantizedWeight<'a>,
    pub(super) gate: QuantizedWeight<'a>,
    pub(super) up: QuantizedWeight<'a>,
    pub(super) down: QuantizedWeight<'a>,
    pub(super) k_ctx: Option<QuantizedWeight<'a>>,
    pub(super) v_ctx: Option<QuantizedWeight<'a>>,
}

/// Quantized draft backbone layers (either all FP8 or all NVFP4).
pub(super) enum Backbone {
    Fp8(Vec<QuantLayer<Fp8Rows>>),
    Nvfp4(Vec<QuantLayer<Nvfp4Matrix>>),
}

impl Backbone {
    pub(super) fn layer(&self, layer: usize) -> BackboneLayer<'_> {
        match self {
            Self::Fp8(layers) => layers[layer].as_layer(QuantizedWeight::Fp8),
            Self::Nvfp4(layers) => layers[layer].as_layer(QuantizedWeight::Nvfp4),
        }
    }
}

pub(super) enum Matrix {
    Bf16(CudaSlice<bf16>),
    Fp8(Fp8Rows),
    Nvfp4(Nvfp4Matrix),
}

/// An approximate Markov head: FP8 weights, a shortlist of tokens, or both.
pub(super) struct Head {
    /// The base logits' weights, or `None` for the shared BF16 LM head.
    pub(super) lm: Option<Matrix>,
    /// The fold rows, or `None` for the exact BF16 fold.
    pub(super) fold: Option<Matrix>,
    /// The shortlist's rows of the fold bias.
    pub(super) fold_bias: Option<CudaSlice<bf16>>,
    pub(super) shortlist: Option<Shortlist>,
}

/// The tokens of a shortlist head: rows `0..ranked` are the ranked and special tokens in
/// ascending id order, then up to `context_cap` context tokens up to fixed `capacity`.
pub(super) struct Shortlist {
    pub(super) ranked: usize,
    pub(super) context_cap: usize,
    pub(super) used: usize,
    pub(super) capacity: usize,
    pub(super) member: Vec<bool>,
    pub(super) context: Vec<i32>,
    /// Row to token id, I32 `[capacity]`.
    pub(super) map: CudaSlice<i32>,
    /// Rows in use, I32 `[1]`.
    pub(super) count: CudaSlice<i32>,
    /// Monotonic page-locked staging buffer for context tokens `ranked..capacity`.
    pub(super) pinned_context: PinnedBuf<i32>,
    /// Recorded on the stream after each async pinned H2D into `map`.
    pub(super) h2d_done: CudaEvent,
    /// Whether `count` lags `used`.
    pub(super) stale: bool,
}

impl Shortlist {
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Drop for Shortlist {
    fn drop(&mut self) {
        let _ = self.h2d_done.synchronize();
    }
}

/// The LM-head fold and its copies for the pruned argmax.
pub(super) struct Fold {
    /// `lm_head · hidden_out`, BF16 `[padded vocab, 256]`.
    pub(super) weight: CudaSlice<bf16>,
    /// `lm_head · hidden_out.bias`, BF16 `[padded vocab]`.
    pub(super) bias: CudaSlice<bf16>,
    /// An E4M3 copy of the weight over the vocabulary.
    pub(super) fp8: Fp8Rows,
    /// The bound on each row's error in the E4M3 copy's products, F32 `[vocab]`.
    pub(super) error: CudaSlice<f32>,
}

/// A BF16 projection that [`Arch::release_layer_bf16`] may have freed.
pub(super) fn freed(w: Option<&CudaSlice<bf16>>) -> anyhow::Result<&CudaSlice<bf16>> {
    w.context("a BF16 projection was freed")
}

/// Quantizes DFlash 2's `fc` projection to NVFP4 or FP8 according to `options`.
pub(super) fn quantize_fc(
    stream: &Arc<CudaStream>,
    kernels: &DraftKernels,
    linear_nvfp4: &LinearNvfp4,
    fc: &CudaSlice<bf16>,
    k: usize,
    options: &DraftOptions,
) -> anyhow::Result<Option<QuantizedFc>> {
    if options.nvfp4_backbone {
        Ok(Some(QuantizedFc::Nvfp4(
            linear_nvfp4.quantize_any(stream, fc, HIDDEN, k)?,
        )))
    } else if options.fp8_backbone {
        let mut out = Fp8Rows::new(stream, HIDDEN, k)?;
        kernels.quantize_rows(stream, fc, None, HIDDEN, 0, &mut out)?;
        Ok(Some(QuantizedFc::Fp8(out)))
    } else {
        Ok(None)
    }
}

/// Quantizes every layer's projections using `quantize`, releasing each layer's BF16 weights
/// right after quantizing that layer so peak VRAM stays low.
pub(super) fn quantize_backbone_with<T>(
    arch: &mut Arch,
    mut quantize: impl FnMut(&CudaSlice<bf16>, usize) -> anyhow::Result<T>,
) -> anyhow::Result<Vec<QuantLayer<T>>> {
    let mut out = Vec::with_capacity(arch.layers());
    for layer in 0..arch.layers() {
        let quantized = {
            let w = arch.layer(layer);
            let (k_ctx, v_ctx) = match &*arch {
                Arch::Stock { weights, .. } => {
                    let c = &weights.layers[layer];
                    (
                        Some(quantize(freed(c.k_ctx.as_ref())?, HIDDEN)?),
                        Some(quantize(freed(c.v_ctx.as_ref())?, HIDDEN)?),
                    )
                }
                Arch::Dflash2 { .. } => (None, None),
            };
            QuantLayer {
                q: quantize(freed(w.q)?, HIDDEN)?,
                k: quantize(freed(w.k)?, HIDDEN)?,
                v: quantize(freed(w.v)?, HIDDEN)?,
                o: quantize(freed(w.o)?, arch.q_width())?,
                gate: quantize(freed(w.gate)?, HIDDEN)?,
                up: quantize(freed(w.up)?, HIDDEN)?,
                down: quantize(freed(w.down)?, arch.mlp_width())?,
                k_ctx,
                v_ctx,
            }
        };
        arch.release_layer_bf16(layer);
        out.push(quantized);
    }
    Ok(out)
}

/// `lm_head · hidden_out` and `lm_head · hidden_out.bias` over the padded vocabulary,
/// and for the pruned argmax an E4M3 copy of the fold and each row's error bound.
pub(super) fn fold(
    stream: &Arc<CudaStream>,
    kernels: &DraftKernels,
    weights: &DraftWeights,
    shared: SharedWeights<'_>,
    padded_vocab: usize,
    vocab: usize,
) -> anyhow::Result<Fold> {
    let mut fold_weight = stream.alloc_zeros(padded_vocab * RANK)?;
    let mut fold_bias = stream.alloc_zeros(padded_vocab)?;
    kernels.fold(
        stream,
        shared.lm_head,
        &weights.markov.hidden_out,
        &weights.markov.hidden_out_bias,
        &mut fold_weight,
        &mut fold_bias,
    )?;
    let mut fold_fp8 = Fp8Rows::new(stream, vocab, RANK)?;
    kernels.quantize_rows(stream, &fold_weight, None, vocab, 0, &mut fold_fp8)?;
    let mut fold_error = stream.alloc_zeros(vocab)?;
    kernels.fold_error(stream, &fold_weight, &fold_fp8, &mut fold_error)?;
    Ok(Fold {
        weight: fold_weight,
        bias: fold_bias,
        fp8: fold_fp8,
        error: fold_error,
    })
}

impl Head {
    /// The approximate head `options` ask for, or `None` for the exact one.
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        kernels: &DraftKernels,
        linear_nvfp4: &LinearNvfp4,
        shared: SharedWeights<'_>,
        fold: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        vocab: usize,
        options: &DraftOptions,
    ) -> anyhow::Result<Option<Self>> {
        let fp8_fold = options.fp8_fold && fold.is_some();
        let Some(ranking) = &options.shortlist else {
            if !options.fp8_head && !options.nvfp4_head && !fp8_fold {
                return Ok(None);
            }
            let quantize = |w: &CudaSlice<bf16>, k: usize| -> anyhow::Result<Matrix> {
                let mut out = Fp8Rows::new(stream, vocab, k)?;
                kernels.quantize_rows(stream, w, None, vocab, 0, &mut out)?;
                Ok(Matrix::Fp8(out))
            };
            let lm = if options.nvfp4_head {
                Some(Matrix::Nvfp4(linear_nvfp4.quantize_any(
                    stream,
                    &shared.lm_head.slice(..vocab * HIDDEN),
                    vocab,
                    HIDDEN,
                )?))
            } else if options.fp8_head {
                Some(quantize(shared.lm_head, HIDDEN)?)
            } else {
                None
            };
            return Ok(Some(Self {
                lm,
                fold: fold
                    .filter(|_| fp8_fold)
                    .map(|(w, _)| quantize(w, RANK))
                    .transpose()?,
                fold_bias: None,
                shortlist: None,
            }));
        };
        let shortlist_rows = options
            .shortlist_rows
            .map_or(Ok(SHORTLIST_ROWS), validate_shortlist_rows)?;
        let context_cap = options
            .context_rows
            .map_or(Ok(CONTEXT_ROWS), validate_context_rows)?;
        let mut member = vec![false; vocab];
        let mut taken = 0;
        for &t in ranking {
            let t = t as usize;
            if taken == shortlist_rows {
                break;
            }
            if t < vocab && !member[t] {
                member[t] = true;
                taken += 1;
            }
        }
        for m in member.iter_mut().skip(FIRST_SPECIAL) {
            *m = true;
        }
        let ids: Vec<i32> = (0..vocab)
            .filter(|&t| member[t])
            .map(i32::try_from)
            .collect::<Result<_, _>>()?;
        let ranked = ids.len();
        let capacity = (ranked + context_cap).min(vocab);
        let mut map = stream.alloc_zeros::<i32>(capacity)?;
        stream.memcpy_htod(&ids, &mut map.slice_mut(..ranked))?;
        let count = stream.clone_htod(&[i32::try_from(ranked)?])?;
        let pinned_context = PinnedBuf::zeros(stream, capacity - ranked)?;
        let h2d_done = sync_event(stream)?;
        let mut head = Self {
            lm: Some(if options.nvfp4_head {
                Matrix::Nvfp4(Nvfp4Matrix::alloc_zeros(stream, capacity, HIDDEN)?)
            } else if options.fp8_head {
                Matrix::Fp8(Fp8Rows::new(stream, capacity, HIDDEN)?)
            } else {
                Matrix::Bf16(stream.alloc_zeros(capacity * HIDDEN)?)
            }),
            fold: match (fold, fp8_fold) {
                (None, _) => None,
                (Some(_), true) => Some(Matrix::Fp8(Fp8Rows::new(stream, capacity, RANK)?)),
                (Some(_), false) => Some(Matrix::Bf16(stream.alloc_zeros(capacity * RANK)?)),
            },
            fold_bias: fold.map(|_| stream.alloc_zeros(capacity)).transpose()?,
            shortlist: Some(Shortlist {
                ranked,
                context_cap,
                used: ranked,
                capacity,
                member,
                context: Vec::new(),
                map,
                count,
                pinned_context,
                h2d_done,
                stale: false,
            }),
        };
        head.gather_shortlist_range(stream, kernels, linear_nvfp4, shared, fold, 0..ranked)?;
        Ok(Some(head))
    }

    /// Copies the head rows of the tokens in `shortlist.map[range]` into rows `range`.
    pub(super) fn gather_shortlist_range(
        &mut self,
        stream: &CudaStream,
        kernels: &DraftKernels,
        linear_nvfp4: &LinearNvfp4,
        shared: SharedWeights<'_>,
        fold: Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)>,
        range: std::ops::Range<usize>,
    ) -> anyhow::Result<()> {
        let list = self.shortlist.as_ref().context("shortlist missing")?;
        let first = range.start;
        let ids = list.map.slice(range);
        let rows = ids.len();
        let copy = |src: &CudaSlice<bf16>, k: usize, dst: &mut Matrix| match dst {
            Matrix::Bf16(dst) => kernels.gather_rows(stream, src, k, &ids, first, dst),
            Matrix::Fp8(dst) => kernels.quantize_rows(stream, src, Some(&ids), rows, first, dst),
            Matrix::Nvfp4(dst) => linear_nvfp4.quantize_indexed(stream, src, &ids, first, dst),
        };
        if let Some(lm) = self.lm.as_mut() {
            copy(shared.lm_head, HIDDEN, lm)?;
        }
        let Some((fold_weight, fold_bias)) = fold else {
            return Ok(());
        };
        if let Some(fold) = self.fold.as_mut() {
            copy(fold_weight, RANK, fold)?;
        }
        if let Some(bias) = self.fold_bias.as_mut() {
            kernels.gather_rows(stream, fold_bias, 1, &ids, first, bias)?;
        }
        Ok(())
    }
}

/// Rows 1 to `steps` of [`Scratch::y`] through the LM head or approximate head into `base`.
#[expect(clippy::too_many_arguments, reason = "the head and the buffers")]
pub(super) fn base_logits(
    linear: &Linear,
    linear_rows: &LinearRows,
    k: &DraftKernels,
    stream: &CudaStream,
    lm_head: &CudaSlice<bf16>,
    head: Option<&Head>,
    s: &mut Scratch,
    steps: usize,
    vocab: usize,
    padded_vocab: usize,
) -> anyhow::Result<(usize, usize)> {
    let list = head.and_then(|h| h.shortlist.as_ref());
    let m_rows = steps.max(2);
    let (rows, ld) = match list {
        Some(list) => (list.capacity(), list.capacity()),
        None => (vocab, padded_vocab),
    };
    match head.and_then(|h| h.lm.as_ref()) {
        None => {
            let y = s.y.slice(HIDDEN..(m_rows + 1) * HIDDEN);
            let mut base = s.base.slice_mut(..m_rows * ld);
            linear.gemm_bf16(stream, &mut [Gemm::new(lm_head, &y, &mut base)], m_rows)?;
        }
        Some(Matrix::Bf16(w)) => {
            let y = s.y.slice(HIDDEN..(m_rows + 1) * HIDDEN);
            let w = w.slice(..rows * HIDDEN);
            let mut base = s.base.slice_mut(..m_rows * rows);
            linear.gemm_bf16(stream, &mut [Gemm::new(&w, &y, &mut base)], m_rows)?;
        }
        Some(Matrix::Fp8(w)) => {
            let y = s.y.slice(HIDDEN..(steps + 1) * HIDDEN);
            if rows == ld && linear_rows.supports(w.k) {
                let mut base = s.base.slice_mut(..steps * rows);
                linear_rows.run(
                    stream,
                    &mut [RowsProduct::fp8_raw(
                        w.values.slice(..rows * w.k),
                        w.scales.slice(..rows),
                        rows,
                        w.k,
                        &y,
                        &mut base,
                    )],
                    steps,
                    Start::Early,
                )?;
            } else {
                let base = s.base.slice_mut(..);
                k.gemm_fp8(stream, &y, steps, &mut [fp8_rows(w, rows, base, ld)])?;
            }
        }
        Some(Matrix::Nvfp4(w)) => {
            let y = s.y.slice(HIDDEN..(steps + 1) * HIDDEN);
            let out_rows = w.rows();
            let mut base = s.base.slice_mut(..steps * out_rows);
            linear_rows.run(
                stream,
                &mut [RowsProduct::nvfp4(w, &y, &mut base)],
                steps,
                Start::Early,
            )?;
            return Ok((rows, out_rows));
        }
    }
    Ok((rows, ld))
}

/// One product of [`project`]: BF16 weight (unless freed), quantized copy, and output.
pub(super) type Projection<'a> = (
    Option<&'a CudaSlice<bf16>>,
    Option<QuantizedWeight<'a>>,
    CudaViewMut<'a, bf16>,
);

fn run_rows_quant_chunk<'a>(
    linear_rows: &LinearRows,
    stream: &CudaStream,
    x: &CudaView<'a, bf16>,
    rows: usize,
    chunk: &mut [(QuantizedWeight<'a>, CudaViewMut<'a, bf16>)],
) -> anyhow::Result<()> {
    let mut batch: Vec<RowsProduct<'_>> = chunk
        .iter_mut()
        .map(|(w, out)| match *w {
            QuantizedWeight::Nvfp4(q) => RowsProduct::nvfp4(q, x, out),
            QuantizedWeight::Fp8(q) => RowsProduct::fp8_raw(
                q.values.slice(..),
                q.scales.slice(..),
                q.rows(),
                q.k,
                x,
                out,
            ),
        })
        .collect();
    linear_rows.run(stream, &mut batch, rows, Start::Early)
}

/// `out = x · weight^T` over `rows` commit rows through [`LinearRows`] in chunks of `MAX_ROWS`.
pub(super) fn project_quant_rows(
    linear_rows: &LinearRows,
    stream: &CudaStream,
    x: &CudaView<'_, bf16>,
    rows: usize,
    products: &mut [(QuantizedWeight<'_>, CudaViewMut<'_, bf16>)],
) -> anyhow::Result<()> {
    let k = x.len() / rows;
    for sub in (0..rows).step_by(crate::ops::linear_rows::MAX_ROWS) {
        let m = crate::ops::linear_rows::MAX_ROWS.min(rows - sub);
        let x_sub = x.slice(sub * k..(sub + m) * k);
        let mut slices: Vec<_> = products
            .iter_mut()
            .map(|(w, out)| {
                let n = out.len() / rows;
                (*w, out.slice_mut(sub * n..(sub + m) * n))
            })
            .collect();
        for chunk in slices.chunks_mut(ROWS_MAX_PRODUCTS) {
            run_rows_quant_chunk(linear_rows, stream, &x_sub, m, chunk)?;
        }
    }
    Ok(())
}

/// `out = x · weight^T` over the 8 block rows using NVFP4, FP8, or BF16 weights.
pub(super) fn project(
    linear: &Linear,
    linear_rows: &LinearRows,
    kernels: &DraftKernels,
    stream: &CudaStream,
    x: &CudaView<'_, bf16>,
    products: &mut [Projection<'_>],
) -> anyhow::Result<()> {
    let all_nvfp4 = products
        .iter()
        .all(|p| matches!(p.1, Some(QuantizedWeight::Nvfp4(_))));
    let all_fp8 = !all_nvfp4
        && products
            .iter()
            .all(|p| matches!(p.1, Some(QuantizedWeight::Fp8(_))));
    if all_nvfp4 || (all_fp8 && linear_rows.supports(x.len() / BLOCK)) {
        if all_nvfp4 {
            let width = x.len() / BLOCK;
            ensure!(
                linear_rows.supports(width),
                "no NVFP4 multi-row product for k = {width}"
            );
        }
        let mut qprods: Vec<_> = products
            .iter_mut()
            .map(|p| Ok((p.1.context("quantized weight missing")?, p.2.slice_mut(..))))
            .collect::<anyhow::Result<_>>()?;
        for chunk in qprods.chunks_mut(ROWS_MAX_PRODUCTS) {
            run_rows_quant_chunk(linear_rows, stream, x, BLOCK, chunk)?;
        }
        return Ok(());
    }
    if all_fp8 {
        for chunk in products.chunks_mut(F8_MAX_PRODUCTS) {
            let mut fp8: Vec<Fp8Product<'_>> = chunk
                .iter_mut()
                .filter_map(|p| {
                    let ld = p.2.len() / BLOCK;
                    match p.1 {
                        Some(QuantizedWeight::Fp8(w)) => {
                            Some(fp8_rows(w, w.rows(), p.2.slice_mut(..), ld))
                        }
                        _ => None,
                    }
                })
                .collect();
            kernels.gemm_fp8(stream, x, BLOCK, &mut fp8)?;
        }
        return Ok(());
    }
    for chunk in products.chunks_mut(MAX_PRODUCTS) {
        let mut gemms: Vec<Gemm<'_, bf16>> = chunk
            .iter_mut()
            .map(|p| Ok(Gemm::new(freed(p.0)?, x, &mut p.2)))
            .collect::<anyhow::Result<_>>()?;
        linear.gemm_bf16(stream, &mut gemms, BLOCK)?;
    }
    Ok(())
}

/// An [`Fp8Product`] over the first `rows` rows of `w`.
pub(super) fn fp8_rows<'a>(
    w: &'a Fp8Rows,
    rows: usize,
    out: CudaViewMut<'a, bf16>,
    ld: usize,
) -> Fp8Product<'a> {
    Fp8Product { w, rows, out, ld }
}

/// One Markov step's argmax over its base logits and latent, or its coupled pick.
pub(super) struct StepArgmax<'a> {
    pub(super) kernels: &'a DraftKernels,
    pub(super) fold: &'a Fold,
    pub(super) head: Option<&'a Head>,
    pub(super) vocab: usize,
    pub(super) softcap: f32,
    pub(super) race: StepRace<'a>,
}

impl StepArgmax<'_> {
    #[expect(clippy::too_many_arguments, reason = "the step's buffers")]
    pub(super) fn run(
        &self,
        stream: &CudaStream,
        step: usize,
        base: &CudaView<'_, bf16>,
        latent: &CudaSlice<f32>,
        logits: Option<CudaViewMut<'_, bf16>>,
        bounds: &mut LogitBounds,
        partials: &mut ArgmaxPartials,
    ) -> anyhow::Result<()> {
        let (k, fold) = (self.kernels, self.fold);
        let approx_fold = self
            .head
            .is_some_and(|h| h.fold.is_some() || h.shortlist.is_some());
        if logits.is_some() && self.head.is_none() {
            return k.markov_fold(
                stream,
                step % 2 == 1,
                &fold.weight,
                &fold.bias,
                base,
                latent,
                self.vocab,
                self.softcap,
                logits,
                partials,
                Some(self.race),
            );
        }
        if !approx_fold {
            return k.markov_pruned(
                stream,
                step % 2 == 1,
                &fold.weight,
                &fold.fp8,
                &fold.error,
                &fold.bias,
                base,
                latent,
                self.vocab,
                self.softcap,
                bounds,
                partials,
                Some(self.race),
            );
        }
        let head = self.head.context("no approximate head")?;
        let list = head.shortlist.as_ref();
        let weight = match &head.fold {
            None => FoldRows::Bf16(&fold.weight),
            Some(Matrix::Bf16(w)) => FoldRows::Bf16(w),
            Some(Matrix::Fp8(w)) => FoldRows::Fp8(w),
            Some(Matrix::Nvfp4(_)) => anyhow::bail!("NVFP4 fold weights are not supported"),
        };
        k.markov_fold_any(
            stream,
            weight,
            head.fold_bias.as_ref().unwrap_or(&fold.bias),
            base,
            latent,
            base.len(),
            list.map(|l| &l.count),
            list.map(|l| &l.map),
            self.softcap,
            partials,
            Some(self.race),
        )
    }
}
