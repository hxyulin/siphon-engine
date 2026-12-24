//! Speculative draft models (DSpark bundled draft and DFlash 2) and their KV/scratch management.

mod batch;
mod commit;
mod head;
mod options;

pub use batch::MAX_BATCH_DRAFT_SEQS;
pub use options::{
    CONTEXT_ROWS, DraftOptions, HEAD_BUCKET, SHORTLIST_ROWS, STEPS, WINDOW, counted_ranking,
    read_ranking, rope_inv_freq, rope_inv_freq_theta, validate_context_rows,
    validate_shortlist_rows,
};

use std::{path::Path, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaGraph, CudaSlice, CudaStream, CudaView};
use half::bf16;
use siphon::TextConfig;

use head::{
    Backbone, Fold, Head, Matrix, QuantLayer, QuantizedFc, QuantizedWeight, StepArgmax,
    base_logits, fold, freed, project, project_quant_rows, quantize_backbone_with, quantize_fc,
};
use options::{COMMIT_ROWS, DFLASH2_SLOTS, EPS, FIRST_SPECIAL, LOCAL_SLOTS, ROPE_THETA};

use crate::{
    DeviceIn,
    gpu::ScratchPool,
    model::{DeviceSpan, GlobalKv},
    ops::{
        draft::{
            ArgmaxPartials, AttentionScratch, BLOCK, CONTROL, DEFAULT_DRAFT_TEMP_SCALE,
            DraftKernels, Fp8Rows, KV_WIDTH, KvCache, LogitBounds, RACE_WORDS, Rope, TOP_K,
            TopkScratch, race_words_sampling,
        },
        linear_fp8::LinearFp8,
        linear_nvfp4::LinearNvfp4,
        linear_rows::LinearRows,
        sample::Sampling,
        spec::TapLayout,
    },
    weights::{
        dflash2::{
            CONV_COEFFICIENTS, ConvWeights, DFLASH2_HEADS, DFLASH2_MLP_WIDTH, DFLASH2_ROPE_THETA,
            DFLASH2_WINDOW, Dflash2LayerWeights, Dflash2Weights,
        },
        draft::{
            DraftLayerWeights, DraftWeights, HEAD_DIM, HEADS, HIDDEN, LAYERS, MLP_WIDTH, RANK,
            SharedWeights,
        },
    },
};

/// The draft's weights, its LM-head fold, its cache and its scratch buffers.
pub struct Draft {
    kernels: DraftKernels,
    linear_rows: LinearRows,
    linear_fp8: LinearFp8,
    linear_nvfp4: LinearNvfp4,
    fp8_dense: bool,
    arch: Arch,
    inv_freq: CudaSlice<f32>,
    caches: Vec<KvCache>,
    capacity: usize,
    committed: usize,
    vocab: usize,
    padded_vocab: usize,
    softcap: f32,
    s: Scratch,
    inputs: RoundInputs,
    graphs: [Option<RoundGraph>; STEPS],
    backbone: Option<Backbone>,
    head: Option<Head>,
    head_copy: Option<CudaSlice<bf16>>,
    batch: Option<batch::BatchDflash2>,
    tree_top2: bool,
    temp_scale: f32,
}

/// Copies of a draft's sliding rings at one committed position in page-locked host memory.
pub struct DraftRings {
    _buf: cudarc::driver::PinnedHostSlice<u8>,
    base: usize,
    layers: usize,
    spans: Vec<(usize, usize)>,
    stream: Arc<CudaStream>,
    committed: usize,
}

impl Drop for DraftRings {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

impl DraftRings {
    #[must_use]
    pub(crate) fn host_spans(&self) -> Vec<(usize, usize)> {
        self.spans
            .iter()
            .map(|&(off, len)| (self.base + off, len))
            .collect()
    }

    pub(crate) fn set_committed(&mut self, committed: usize) {
        self.committed = committed;
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        0
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "one per draft, never moved after load"
)]
enum Arch {
    Stock {
        weights: DraftWeights,
        fold: Fold,
        alpha: CudaSlice<f32>,
    },
    Dflash2 {
        weights: Dflash2Weights,
        fc_quant: Option<QuantizedFc>,
        mask_embed: CudaSlice<bf16>,
    },
}

type ContextLayerRefs<'a> = (
    Option<&'a CudaSlice<bf16>>,
    Option<&'a CudaSlice<bf16>>,
    &'a CudaSlice<bf16>,
);

struct ContextRefs<'a> {
    fc: Option<&'a CudaSlice<bf16>>,
    fc_quant: Option<QuantizedWeight<'a>>,
    hidden_norm: &'a CudaSlice<bf16>,
    layers: Vec<ContextLayerRefs<'a>>,
}

struct LayerRefs<'a> {
    input_norm: &'a CudaSlice<bf16>,
    post_attention_norm: &'a CudaSlice<bf16>,
    q: Option<&'a CudaSlice<bf16>>,
    k: Option<&'a CudaSlice<bf16>>,
    v: Option<&'a CudaSlice<bf16>>,
    o: Option<&'a CudaSlice<bf16>>,
    q_norm: &'a CudaSlice<bf16>,
    k_norm: &'a CudaSlice<bf16>,
    gate: Option<&'a CudaSlice<bf16>>,
    up: Option<&'a CudaSlice<bf16>>,
    down: Option<&'a CudaSlice<bf16>>,
    convs: Option<(&'a ConvWeights, &'a ConvWeights)>,
}

impl<'a> From<&'a DraftLayerWeights> for LayerRefs<'a> {
    fn from(w: &'a DraftLayerWeights) -> Self {
        Self {
            input_norm: &w.input_norm,
            post_attention_norm: &w.post_attention_norm,
            q: w.q.as_ref(),
            k: w.k.as_ref(),
            v: w.v.as_ref(),
            o: w.o.as_ref(),
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            gate: w.gate.as_ref(),
            up: w.up.as_ref(),
            down: w.down.as_ref(),
            convs: None,
        }
    }
}

impl<'a> From<&'a Dflash2LayerWeights> for LayerRefs<'a> {
    fn from(w: &'a Dflash2LayerWeights) -> Self {
        Self {
            input_norm: &w.input_norm,
            post_attention_norm: &w.post_attention_norm,
            q: w.q.as_ref(),
            k: w.k.as_ref(),
            v: w.v.as_ref(),
            o: w.o.as_ref(),
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            gate: w.gate.as_ref(),
            up: w.up.as_ref(),
            down: w.down.as_ref(),
            convs: Some((&w.attention_conv, &w.mlp_conv)),
        }
    }
}

impl Arch {
    fn layers(&self) -> usize {
        match self {
            Self::Stock { weights, .. } => weights.layers.len(),
            Self::Dflash2 { weights, .. } => weights.layers.len(),
        }
    }

    fn release_layer_bf16(&mut self, layer: usize) {
        macro_rules! release {
            ($w:expr) => {{
                $w.q = None;
                $w.k = None;
                $w.v = None;
                $w.o = None;
                $w.gate = None;
                $w.up = None;
                $w.down = None;
            }};
        }
        match self {
            Self::Stock { weights, .. } => {
                let w = &mut weights.layers[layer];
                release!(w);
                w.k_ctx = None;
                w.v_ctx = None;
            }
            Self::Dflash2 { weights, .. } => release!(&mut weights.layers[layer]),
        }
    }

    fn layer(&self, layer: usize) -> LayerRefs<'_> {
        match self {
            Self::Stock { weights, .. } => (&weights.layers[layer]).into(),
            Self::Dflash2 { weights, .. } => (&weights.layers[layer]).into(),
        }
    }

    fn global(&self, layer: usize) -> bool {
        matches!(self, Self::Stock { .. }) && layer == 1
    }

    fn slots(&self, layer: usize, capacity: usize) -> usize {
        match self {
            Self::Dflash2 { .. } => DFLASH2_SLOTS,
            Self::Stock { .. } if self.global(layer) => capacity,
            Self::Stock { .. } => LOCAL_SLOTS,
        }
    }

    fn attention_window(&self, layer: usize) -> (usize, usize) {
        match self {
            Self::Dflash2 { .. } => (DFLASH2_WINDOW - 1, DFLASH2_WINDOW),
            Self::Stock { .. } if self.global(layer) => (0, 0),
            Self::Stock { .. } => (WINDOW, 0),
        }
    }

    fn q_width(&self) -> usize {
        match self {
            Self::Dflash2 { .. } => DFLASH2_HEADS * HEAD_DIM,
            Self::Stock { .. } => HEADS * HEAD_DIM,
        }
    }

    fn mlp_width(&self) -> usize {
        match self {
            Self::Dflash2 { .. } => DFLASH2_MLP_WIDTH,
            Self::Stock { .. } => MLP_WIDTH,
        }
    }

    fn rope(&self) -> Rope {
        match self {
            Self::Stock { .. } => Rope::F32,
            Self::Dflash2 { .. } => Rope::Bf16Ops,
        }
    }

    fn rope_theta(&self) -> f64 {
        match self {
            Self::Dflash2 { .. } => DFLASH2_ROPE_THETA,
            Self::Stock { .. } => ROPE_THETA,
        }
    }

    fn mask_embed(&self) -> &CudaSlice<bf16> {
        match self {
            Self::Stock { weights, .. } => &weights.mask_embed,
            Self::Dflash2 { mask_embed, .. } => mask_embed,
        }
    }

    fn norm(&self) -> &CudaSlice<bf16> {
        match self {
            Self::Stock { weights, .. } => &weights.norm,
            Self::Dflash2 { weights, .. } => &weights.norm,
        }
    }

    fn fold_rows(&self) -> Option<(&CudaSlice<bf16>, &CudaSlice<bf16>)> {
        match self {
            Self::Stock { fold, .. } => Some((&fold.weight, &fold.bias)),
            Self::Dflash2 { .. } => None,
        }
    }

    fn context(&self) -> Option<ContextRefs<'_>> {
        match self {
            Self::Stock { .. } => None,
            Self::Dflash2 {
                weights, fc_quant, ..
            } => Some(ContextRefs {
                fc: weights.fc.as_ref(),
                fc_quant: fc_quant.as_ref().map(QuantizedFc::as_weight),
                hidden_norm: &weights.hidden_norm,
                layers: weights
                    .layers
                    .iter()
                    .map(|l| (l.k.as_ref(), l.v.as_ref(), &l.k_norm))
                    .collect(),
            }),
        }
    }

    fn taps(&self) -> TapLayout {
        match self {
            Self::Stock { .. } => TapLayout::stock(),
            Self::Dflash2 { weights, .. } => weights.taps.clone(),
        }
    }

    fn tap_count(&self) -> usize {
        self.taps().len()
    }
}

/// A round's inputs in device memory, for [`Draft::run_round`] and [`Draft::replay_round`].
pub struct RoundInputs {
    pub taps: CudaSlice<bf16>,
    pub control: CudaSlice<i32>,
    pub race: CudaSlice<u32>,
}

struct RoundGraph {
    graph: CudaGraph,
    lm_head: u64,
}

// SAFETY: a graph exec may be launched from any thread with its context bound, and the draft
// launches it only through `&mut Draft`.
unsafe impl Send for RoundGraph {}

struct Scratch {
    mixed: CudaSlice<bf16>,
    ctx_k: CudaSlice<bf16>,
    ctx_v: CudaSlice<bf16>,
    round_mixed: CudaSlice<bf16>,
    round_k: CudaSlice<bf16>,
    round_v: CudaSlice<bf16>,
    f: CudaSlice<bf16>,
    residual: CudaSlice<bf16>,
    h: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    mlp: CudaSlice<bf16>,
    y: CudaSlice<bf16>,
    attention: AttentionScratch,
    base: CudaSlice<bf16>,
    context_in: CudaSlice<f32>,
    context: CudaSlice<f32>,
    state: [CudaSlice<f32>; 2],
    latent: CudaSlice<f32>,
    partials: ArgmaxPartials,
    bounds: LogitBounds,
    ids: CudaSlice<i32>,
    confidence: CudaSlice<f32>,
    alt_ids: CudaSlice<i32>,
    alt_conf: CudaSlice<f32>,
    branch_ids: CudaSlice<i32>,
    fallback_topk: Option<(TopkScratch, CudaSlice<f32>, CudaSlice<i32>)>,
    logits: Option<CudaSlice<bf16>>,
    dflash: Option<DflashScratch>,
    dflash2: Option<Dflash2Scratch>,
}

struct Dflash2Scratch {
    coef_attention: CudaSlice<bf16>,
    coef_mlp: CudaSlice<bf16>,
    conv: CudaSlice<bf16>,
    topk: TopkScratch,
    cand: CudaSlice<i32>,
    unary: CudaSlice<f32>,
    q_probs: CudaSlice<f32>,
    branch_q_probs: CudaSlice<f32>,
    hp: CudaSlice<bf16>,
}

struct DflashScratch {
    raw: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    round_raw: CudaSlice<bf16>,
    round_normed: CudaSlice<bf16>,
}

impl Scratch {
    fn new(stream: &Arc<CudaStream>, config: &TextConfig, arch: &Arch) -> anyhow::Result<Self> {
        let z = |n: usize| stream.alloc_zeros::<bf16>(n);
        let zf = |n: usize| stream.alloc_zeros::<f32>(n);
        let dflash = matches!(arch, Arch::Dflash2 { .. })
            .then(|| -> anyhow::Result<_> {
                Ok(DflashScratch {
                    raw: z(COMMIT_ROWS * HIDDEN)?,
                    normed: z(COMMIT_ROWS * HIDDEN)?,
                    round_raw: z(BLOCK * HIDDEN)?,
                    round_normed: z(BLOCK * HIDDEN)?,
                })
            })
            .transpose()?;
        let dflash2 = matches!(arch, Arch::Dflash2 { .. })
            .then(|| -> anyhow::Result<_> {
                Ok(Dflash2Scratch {
                    coef_attention: z(BLOCK * CONV_COEFFICIENTS)?,
                    coef_mlp: z(BLOCK * CONV_COEFFICIENTS)?,
                    conv: z(BLOCK * HIDDEN)?,
                    topk: TopkScratch::new(stream)?,
                    cand: stream.alloc_zeros(STEPS * TOP_K)?,
                    unary: zf(STEPS * TOP_K)?,
                    q_probs: zf(STEPS * TOP_K)?,
                    branch_q_probs: zf(STEPS * TOP_K)?,
                    hp: z(STEPS * RANK)?,
                })
            })
            .transpose()?;
        let (q_width, mlp_width) = (arch.q_width(), arch.mlp_width());
        Ok(Self {
            mixed: z(COMMIT_ROWS * HIDDEN)?,
            ctx_k: z(COMMIT_ROWS * KV_WIDTH)?,
            ctx_v: z(COMMIT_ROWS * KV_WIDTH)?,
            round_mixed: z(LAYERS * BLOCK * HIDDEN)?,
            round_k: z(arch.layers() * BLOCK * KV_WIDTH)?,
            round_v: z(arch.layers() * BLOCK * KV_WIDTH)?,
            f: z(HIDDEN)?,
            residual: z(BLOCK * HIDDEN)?,
            h: z(BLOCK * HIDDEN)?,
            q: z(BLOCK * q_width)?,
            k: z(BLOCK * KV_WIDTH)?,
            v: z(BLOCK * KV_WIDTH)?,
            attn: z(BLOCK * q_width)?,
            o: z(BLOCK * HIDDEN)?,
            gate: z(BLOCK * mlp_width)?,
            up: z(BLOCK * mlp_width)?,
            act: z(BLOCK * mlp_width)?,
            mlp: z(BLOCK * HIDDEN)?,
            y: z(BLOCK * HIDDEN)?,
            attention: AttentionScratch::new(stream)?,
            base: z(STEPS * config.vocab_size)?,
            context_in: zf(STEPS * 2 * HIDDEN)?,
            context: zf(STEPS * 3 * RANK)?,
            state: [zf(RANK)?, zf(RANK)?],
            latent: zf(RANK)?,
            partials: ArgmaxPartials::new(stream)?,
            bounds: LogitBounds::new(stream, config.unpadded_vocab_size)?,
            ids: stream.alloc_zeros(STEPS)?,
            confidence: stream.alloc_zeros(STEPS)?,
            alt_ids: stream.alloc_zeros(STEPS)?,
            alt_conf: stream.alloc_zeros(STEPS)?,
            branch_ids: stream.alloc_zeros(STEPS)?,
            fallback_topk: None,
            logits: None,
            dflash,
            dflash2,
        })
    }
}

pub(super) fn copy_ring_spans(
    stream: &CudaStream,
    dev_spans: &[DeviceSpan],
    layers: usize,
    rings: &DraftRings,
    to_host: bool,
    ctx: &str,
) -> anyhow::Result<()> {
    ensure!(
        rings.layers == layers,
        "the copies have {} layers, the draft {layers}",
        rings.layers
    );
    ensure!(
        dev_spans.len() == rings.spans.len(),
        "the copies have {} spans, the draft {}",
        rings.spans.len(),
        dev_spans.len()
    );
    for (dev, &(off, len)) in dev_spans.iter().zip(&rings.spans) {
        ensure!(dev.bytes == len, "the draft ring buffer sizes differ");
        // SAFETY: `rings._buf` is a live pinned host allocation sized for `off + len` and
        // `dev.ptr` is a valid device slice; `stream` orders all accesses.
        let res = unsafe {
            if to_host {
                cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    (rings.base + off) as *mut std::ffi::c_void,
                    dev.ptr,
                    len,
                    stream.cu_stream(),
                )
            } else {
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    dev.ptr,
                    (rings.base + off) as *const std::ffi::c_void,
                    len,
                    stream.cu_stream(),
                )
            }
        };
        res.result().with_context(|| ctx.to_owned())?;
    }
    Ok(())
}

impl Draft {
    /// Uploads the fold and allocates the cache and scratch (exact draft).
    pub fn new(
        stream: &Arc<CudaStream>,
        config: &TextConfig,
        weights: DraftWeights,
        shared: SharedWeights<'_>,
        capacity: usize,
    ) -> anyhow::Result<Self> {
        Self::with_options(
            stream,
            config,
            weights,
            shared,
            capacity,
            &DraftOptions::default(),
        )
    }

    /// [`Self::new`] with the approximations in `options`.
    pub fn with_options(
        stream: &Arc<CudaStream>,
        config: &TextConfig,
        weights: DraftWeights,
        shared: SharedWeights<'_>,
        capacity: usize,
        options: &DraftOptions,
    ) -> anyhow::Result<Self> {
        let kernels = DraftKernels::load(stream.context())?;
        let linear_nvfp4 = LinearNvfp4::load(stream.context())?;
        check_lm_head(config, shared)?;
        let fold = fold(
            stream,
            &kernels,
            &weights,
            shared,
            config.vocab_size,
            config.unpadded_vocab_size,
        )?;
        let alpha: Vec<f32> = weights.alpha.iter().flatten().copied().collect();
        let alpha = stream.clone_htod(&alpha)?;
        let arch = Arch::Stock {
            weights,
            fold,
            alpha,
        };
        Self::build(
            stream,
            config,
            kernels,
            linear_nvfp4,
            arch,
            shared,
            capacity,
            options,
            None,
        )
    }

    /// Loads Inco AI's DFlash 2 drafter directly from `dir`, streaming BF16 projections
    /// through an ephemeral `ScratchPool` when `options` quantizes the backbone.
    pub fn load_dflash2(
        stream: &Arc<CudaStream>,
        dir: &Path,
        config: &TextConfig,
        shared: SharedWeights<'_>,
        capacity: usize,
        options: &DraftOptions,
    ) -> anyhow::Result<Self> {
        ensure!(
            !(options.fp8_backbone && options.nvfp4_backbone),
            "fp8_backbone and nvfp4_backbone are mutually exclusive"
        );
        if !options.nvfp4_backbone && !options.fp8_backbone {
            let weights = Dflash2Weights::load(dir, config, stream)?;
            return Self::dflash2(stream, config, weights, shared, capacity, options);
        }
        let kernels = DraftKernels::load(stream.context())?;
        let linear_nvfp4 = LinearNvfp4::load(stream.context())?;
        check_lm_head(config, shared)?;
        let (weights, fc_quant, backbone) = if options.nvfp4_backbone {
            let (weights, fc_quant, layers) = Dflash2Weights::load_quantized(
                dir,
                config,
                stream,
                |fc, k| quantize_fc(stream, &kernels, &linear_nvfp4, fc, k, options),
                |w, k| {
                    ensure!(w.len().is_multiple_of(k), "weight is not [rows, {k}]");
                    linear_nvfp4.quantize_any(stream, w, w.len() / k, k)
                },
            )?;
            (
                weights,
                fc_quant,
                Backbone::Nvfp4(layers.into_iter().map(QuantLayer::from_dflash2).collect()),
            )
        } else {
            let (weights, fc_quant, layers) = Dflash2Weights::load_quantized(
                dir,
                config,
                stream,
                |fc, k| quantize_fc(stream, &kernels, &linear_nvfp4, fc, k, options),
                |w, k| {
                    let rows = w.len() / k;
                    let mut out = Fp8Rows::new(stream, rows, k)?;
                    kernels.quantize_rows(stream, w, None, rows, 0, &mut out)?;
                    Ok(out)
                },
            )?;
            (
                weights,
                fc_quant,
                Backbone::Fp8(layers.into_iter().map(QuantLayer::from_dflash2).collect()),
            )
        };
        let mask_embed = compute_dflash2_mask_embed(stream, &kernels, shared, weights.mask_token)?;
        let arch = Arch::Dflash2 {
            weights,
            fc_quant,
            mask_embed,
        };
        Self::build(
            stream,
            config,
            kernels,
            linear_nvfp4,
            arch,
            shared,
            capacity,
            options,
            Some(backbone),
        )
    }

    /// Inco AI's DFlash 2 drafter ([`Dflash2Weights`]) in place of the bundled draft.
    pub fn dflash2(
        stream: &Arc<CudaStream>,
        config: &TextConfig,
        mut weights: Dflash2Weights,
        shared: SharedWeights<'_>,
        capacity: usize,
        options: &DraftOptions,
    ) -> anyhow::Result<Self> {
        let kernels = DraftKernels::load(stream.context())?;
        let linear_nvfp4 = LinearNvfp4::load(stream.context())?;
        check_lm_head(config, shared)?;
        let fc_k = weights.taps.len() * HIDDEN;
        let fc_quant = quantize_fc(
            stream,
            &kernels,
            &linear_nvfp4,
            freed(weights.fc.as_ref())?,
            fc_k,
            options,
        )?;
        if fc_quant.is_some() && matches!(fc_k, 2304 | 4608 | 6912 | 9216) {
            weights.fc = None;
        }
        let mask_embed = compute_dflash2_mask_embed(stream, &kernels, shared, weights.mask_token)?;
        let arch = Arch::Dflash2 {
            weights,
            fc_quant,
            mask_embed,
        };
        Self::build(
            stream,
            config,
            kernels,
            linear_nvfp4,
            arch,
            shared,
            capacity,
            options,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "constructs draft with loaded kernels and options"
    )]
    fn build(
        stream: &Arc<CudaStream>,
        config: &TextConfig,
        kernels: DraftKernels,
        linear_nvfp4: LinearNvfp4,
        mut arch: Arch,
        shared: SharedWeights<'_>,
        capacity: usize,
        options: &DraftOptions,
        pre_quantized_backbone: Option<Backbone>,
    ) -> anyhow::Result<Self> {
        ensure!(
            !(options.fp8_backbone && options.nvfp4_backbone),
            "fp8_backbone and nvfp4_backbone are mutually exclusive"
        );
        ensure!(
            !(options.fp8_head && options.nvfp4_head),
            "fp8_head and nvfp4_head are mutually exclusive"
        );
        ensure!(
            capacity >= LOCAL_SLOTS,
            "capacity {capacity} is below the {LOCAL_SLOTS} positions of a window and a block"
        );
        ensure!(
            config.final_logit_softcapping > 0.0,
            "the draft's confidences need a positive logit softcap"
        );
        let padded_vocab = config.vocab_size;
        let inv_freq = rope_inv_freq_theta(arch.rope_theta());
        let caches = (0..arch.layers())
            .map(|layer| {
                let fp8 =
                    options.fp8_kv && (arch.global(layer) || matches!(arch, Arch::Dflash2 { .. }));
                let slots = arch.slots(layer, capacity);
                match shared.kv_pool {
                    Some(pool) if arch.global(layer) => KvCache::pooled(stream, slots, fp8, pool),
                    _ => KvCache::with_format(stream, slots, fp8),
                }
            })
            .collect::<anyhow::Result<_>>()?;
        let s = Scratch::new(stream, config, &arch)?;
        let backbone = if let Some(b) = pre_quantized_backbone {
            Some(b)
        } else if options.nvfp4_backbone {
            Some(Backbone::Nvfp4(quantize_backbone_with(
                &mut arch,
                |w, k| {
                    ensure!(w.len().is_multiple_of(k), "weight is not [rows, {k}]");
                    linear_nvfp4.quantize_any(stream, w, w.len() / k, k)
                },
            )?))
        } else if options.fp8_backbone {
            Some(Backbone::Fp8(quantize_backbone_with(&mut arch, |w, k| {
                let rows = w.len() / k;
                let mut out = Fp8Rows::new(stream, rows, k)?;
                kernels.quantize_rows(stream, w, None, rows, 0, &mut out)?;
                Ok(out)
            })?))
        } else {
            None
        };
        let round_taps = stream.alloc_zeros(BLOCK * arch.tap_count() * HIDDEN)?;
        let head = Head::new(
            stream,
            &kernels,
            &linear_nvfp4,
            shared,
            arch.fold_rows(),
            config.unpadded_vocab_size,
            options,
        )?;
        let head_copy = if shared.lm_head_on_host && head.as_ref().is_none_or(|h| h.lm.is_none()) {
            let mut copy = stream.alloc_zeros(shared.lm_head.len())?;
            stream.memcpy_dtod(shared.lm_head, &mut copy)?;
            Some(copy)
        } else {
            None
        };
        Ok(Self {
            kernels,
            linear_rows: LinearRows::load(stream.context())?,
            linear_fp8: LinearFp8::load(stream.context())?,
            linear_nvfp4,
            fp8_dense: false,
            arch,
            inv_freq: stream.clone_htod(&inv_freq)?,
            caches,
            capacity,
            committed: 0,
            vocab: config.unpadded_vocab_size,
            padded_vocab,
            softcap: config.final_logit_softcapping,
            s,
            inputs: RoundInputs {
                taps: round_taps,
                control: stream.alloc_zeros(CONTROL)?,
                race: stream.alloc_zeros(RACE_WORDS)?,
            },
            graphs: Default::default(),
            backbone,
            head,
            head_copy,
            batch: None,
            tree_top2: false,
            temp_scale: DEFAULT_DRAFT_TEMP_SCALE,
        })
    }

    pub fn set_temp_scale(&mut self, scale: f32) -> anyhow::Result<()> {
        ensure!(
            scale.is_finite() && scale > 0.0,
            "draft temp_scale must be finite and positive, got {scale}"
        );
        self.temp_scale = scale;
        Ok(())
    }

    #[must_use]
    pub fn temp_scale(&self) -> f32 {
        self.temp_scale
    }

    #[must_use]
    pub fn dflash2_distributions(&self) -> Option<(CudaView<'_, i32>, CudaView<'_, f32>)> {
        self.s
            .dflash2
            .as_ref()
            .map(|d2| (d2.cand.slice(..), d2.q_probs.slice(..)))
    }

    #[must_use]
    pub fn tap_layout(&self) -> TapLayout {
        self.arch.taps()
    }

    pub fn set_fp8_dense(&mut self, on: bool) -> anyhow::Result<()> {
        if self.fp8_dense != on {
            self.fp8_dense = on;
            if let Some(b) = self.batch.as_mut() {
                b.clear_graphs();
            }
        }
        Ok(())
    }

    fn row_len(&self) -> usize {
        self.arch.tap_count() * HIDDEN
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn committed(&self) -> usize {
        self.committed
    }

    pub fn skip_to_for_benchmark(&mut self, position: usize) -> anyhow::Result<()> {
        ensure!(
            position <= self.capacity,
            "the draft's cache cannot hold position {position}"
        );
        if let Some(stream) = self.caches.first().map(|c| Arc::clone(c.k.stream())) {
            self.map(position + BLOCK, &stream)?;
        }
        self.committed = position;
        Ok(())
    }

    pub fn map(&mut self, end: usize, stream: &CudaStream) -> anyhow::Result<()> {
        let end = end.next_multiple_of(crate::model::MAP_POSITIONS);
        for c in &mut self.caches {
            c.map(end, stream)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn pages_to(&self, end: usize) -> usize {
        let end = end.next_multiple_of(crate::model::MAP_POSITIONS);
        self.caches.iter().map(|c| c.pages_to(end)).sum()
    }

    #[must_use]
    pub fn held_pages(&self) -> usize {
        self.caches.iter().map(KvCache::held_pages).sum()
    }

    #[must_use]
    pub fn mapped(&self) -> usize {
        self.caches
            .iter()
            .filter(|c| c.slots >= self.capacity)
            .map(KvCache::mapped)
            .min()
            .unwrap_or(0)
    }

    pub fn unmap_from(&mut self, positions: usize, stream: &CudaStream) -> anyhow::Result<()> {
        if !self.caches.iter().any(KvCache::is_pooled) {
            return Ok(());
        }
        stream.synchronize()?;
        let keep = positions.next_multiple_of(crate::model::MAP_POSITIONS);
        for c in &mut self.caches {
            c.unmap_from(keep)?;
        }
        self.committed = self.committed.min(positions);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.committed = 0;
        let Some(list) = self.head.as_mut().and_then(|h| h.shortlist.as_mut()) else {
            return;
        };
        let _ = list.h2d_done.synchronize();
        for &t in &list.context {
            if let Ok(t) = usize::try_from(t) {
                list.member[t] = false;
            }
        }
        list.context.clear();
        list.used = list.ranked;
        list.stale = true;
    }

    #[must_use]
    pub fn cached_graph_counts(&self) -> (usize, usize) {
        let single = self.graphs.iter().filter(|g| g.is_some()).count();
        let batch = self
            .batch
            .as_ref()
            .map_or(0, batch::BatchDflash2::graph_count);
        (single, batch)
    }

    #[must_use]
    pub fn has_global_layers(&self) -> bool {
        self.caches.iter().any(|c| c.slots >= self.capacity)
    }

    pub(crate) fn ring_spans(&self, stream: &CudaStream) -> Vec<DeviceSpan> {
        self.caches
            .iter()
            .filter(|c| c.slots < self.capacity)
            .flat_map(|c| [DeviceSpan::of(&*c.k, stream), DeviceSpan::of(&*c.v, stream)])
            .collect()
    }

    pub(crate) fn global_kv(&self, stream: &CudaStream) -> GlobalKv {
        let globals: Vec<&KvCache> = self
            .caches
            .iter()
            .filter(|c| c.slots >= self.capacity)
            .collect();
        GlobalKv {
            caches: globals
                .iter()
                .flat_map(|c| {
                    [
                        DeviceSpan::of(&*c.k, stream).ptr,
                        DeviceSpan::of(&*c.v, stream).ptr,
                    ]
                })
                .collect(),
            position_bytes: globals
                .iter()
                .flat_map(|c| [KV_WIDTH * if c.fp8 { 1 } else { 2 }; 2])
                .collect(),
            capacity: self.capacity,
        }
    }

    pub(crate) fn set_loaded(&mut self, committed: usize) -> anyhow::Result<()> {
        ensure!(
            committed <= self.capacity,
            "the draft's cache cannot hold position {committed}"
        );
        self.committed = committed;
        Ok(())
    }

    pub fn rings(&self, stream: &Arc<CudaStream>) -> anyhow::Result<DraftRings> {
        let dev_spans = self.ring_spans(stream);
        let mut total = 0usize;
        let mut spans = Vec::with_capacity(dev_spans.len());
        for s in &dev_spans {
            spans.push((total, s.bytes));
            total += s.bytes;
        }
        // SAFETY: bytes are written by async D2H before any H2D or host copy reads them.
        let mut buf = unsafe {
            stream
                .context()
                .alloc_pinned_with_flags::<u8>(total.max(1), 0)
        }
        .context("allocating pinned host memory for draft rings")?;
        let base = buf.as_mut_ptr()? as usize;
        Ok(DraftRings {
            _buf: buf,
            base,
            layers: self.caches.len(),
            spans,
            stream: Arc::clone(stream),
            committed: 0,
        })
    }

    pub fn save_rings(
        &self,
        stream: &Arc<CudaStream>,
        rings: &mut DraftRings,
    ) -> anyhow::Result<()> {
        let dev_spans = self.ring_spans(stream);
        copy_ring_spans(
            stream,
            &dev_spans,
            self.caches.len(),
            rings,
            true,
            "saving draft rings to pinned host memory",
        )?;
        rings.committed = self.committed;
        Ok(())
    }

    pub fn restore_rings(
        &mut self,
        stream: &Arc<CudaStream>,
        rings: &DraftRings,
    ) -> anyhow::Result<()> {
        let dev_spans = self.ring_spans(stream);
        copy_ring_spans(
            stream,
            &dev_spans,
            self.caches.len(),
            rings,
            false,
            "restoring draft rings from pinned host memory",
        )?;
        self.committed = rings.committed;
        Ok(())
    }

    fn sync_shortlist(&mut self, stream: &CudaStream) -> anyhow::Result<()> {
        if let Some(list) = self.head.as_mut().and_then(|h| h.shortlist.as_mut())
            && list.stale
        {
            self.kernels
                .set_i32(stream, &mut list.count, i32::try_from(list.used)?)?;
            list.stale = false;
        }
        Ok(())
    }

    #[must_use]
    pub fn context_capacity(&self) -> usize {
        self.head
            .as_ref()
            .and_then(|h| h.shortlist.as_ref())
            .map_or(0, |s| s.context_cap)
    }

    pub fn note_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        shared: SharedWeights<'_>,
        tokens: &[i32],
    ) -> anyhow::Result<()> {
        let Some(head) = self.head.as_mut() else {
            return Ok(());
        };
        let Some(list) = head.shortlist.as_mut() else {
            return Ok(());
        };
        let first = list.used;
        let capacity = list.capacity();
        let ctx_start = first - list.ranked;
        let mut added = 0usize;
        {
            let staging = list.pinned_context.as_mut_slice();
            for &t in tokens {
                let Ok(i) = usize::try_from(t) else { continue };
                if i < self.vocab && !list.member[i] && first + added < capacity {
                    list.member[i] = true;
                    list.context.push(t);
                    staging[ctx_start + added] = t;
                    added += 1;
                }
            }
        }
        if added == 0 {
            return Ok(());
        }
        list.used += added;
        let new_used = list.used;
        list.pinned_context.copy_range_to_device(
            stream,
            ctx_start..ctx_start + added,
            &mut list.map.slice_mut(first..new_used),
        )?;
        list.h2d_done.record(stream)?;
        self.kernels
            .set_i32(stream, &mut list.count, i32::try_from(new_used)?)?;
        list.stale = false;
        head.gather_shortlist_range(
            stream,
            &self.kernels,
            &self.linear_nvfp4,
            shared,
            self.arch.fold_rows(),
            first..new_used,
        )
    }

    pub fn record_logits(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        ensure!(
            matches!(self.arch, Arch::Stock { .. }),
            "only the bundled draft records its Markov logits"
        );
        if self.s.logits.is_none() {
            self.s.logits = Some(stream.alloc_zeros(STEPS * self.vocab)?);
            self.graphs = Default::default();
        }
        Ok(())
    }

    pub fn set_sampling(
        &mut self,
        stream: &Arc<CudaStream>,
        sampling: Sampling,
    ) -> anyhow::Result<()> {
        let words = race_words_sampling(sampling, self.temp_scale);
        stream.memcpy_htod(&words, &mut self.inputs.race)?;
        Ok(())
    }

    fn prepare_round_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        taps: &CudaView<'_, bf16>,
        start: usize,
        allow_empty: bool,
    ) -> anyhow::Result<usize> {
        let row_len = self.row_len();
        ensure!(
            taps.len().is_multiple_of(row_len)
                && taps.len() <= BLOCK * row_len
                && (allow_empty || !taps.is_empty()),
            "taps have {} elements, not a valid multiple of {row_len} up to {BLOCK} rows",
            taps.len()
        );
        let rows = taps.len() / row_len;
        ensure!(
            start <= self.committed,
            "committing from {start} would skip positions {}..{start}",
            self.committed
        );
        ensure!(
            start + rows + BLOCK <= self.capacity,
            "the block at {} exceeds the capacity {}",
            start + rows,
            self.capacity
        );
        self.map(start + rows + BLOCK, stream)?;
        self.sync_shortlist(stream)?;
        if rows > 0 {
            let mut dst = self.inputs.taps.slice_mut(..rows * row_len);
            stream.memcpy_dtod(taps, &mut dst)?;
        }
        Ok(rows)
    }

    pub fn set_round_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        taps: &impl DeviceIn<bf16>,
        start: usize,
        anchor: &impl DeviceIn<i32>,
    ) -> anyhow::Result<()> {
        let taps = taps.view();
        let rows = self.prepare_round_inputs(stream, &taps, start, true)?;
        self.kernels
            .set_control(stream, &mut self.inputs.control, start, rows, anchor)?;
        self.committed = start + rows;
        Ok(())
    }

    pub fn set_round_inputs_kept(
        &mut self,
        stream: &Arc<CudaStream>,
        taps: &impl DeviceIn<bf16>,
        start: usize,
        kept: &CudaView<'_, i32>,
        anchor: &impl DeviceIn<i32>,
    ) -> anyhow::Result<()> {
        let taps = taps.view();
        let rows = self.prepare_round_inputs(stream, &taps, start, false)?;
        self.kernels.set_control_kept(
            stream,
            &mut self.inputs.control,
            start,
            kept,
            rows,
            anchor,
        )?;
        self.committed = start + rows;
        Ok(())
    }

    #[must_use]
    pub fn draft_ids(&self) -> &CudaSlice<i32> {
        &self.s.ids
    }

    #[must_use]
    pub fn confidences(&self) -> &CudaSlice<f32> {
        &self.s.confidence
    }

    pub fn set_tree_top2(&mut self, enable: bool) {
        if self.tree_top2 != enable {
            self.tree_top2 = enable;
            self.graphs = Default::default();
        }
    }

    #[must_use]
    pub fn alt_ids(&self) -> &CudaSlice<i32> {
        &self.s.alt_ids
    }

    #[must_use]
    pub fn alt_confidences(&self) -> &CudaSlice<f32> {
        &self.s.alt_conf
    }

    #[must_use]
    pub fn y(&self) -> &CudaSlice<bf16> {
        &self.s.y
    }

    #[must_use]
    pub fn base_logits(&self) -> &CudaSlice<bf16> {
        &self.s.base
    }

    #[must_use]
    pub fn markov_logits(&self) -> Option<&CudaSlice<bf16>> {
        self.s.logits.as_ref()
    }
}

fn check_lm_head(config: &TextConfig, shared: SharedWeights<'_>) -> anyhow::Result<()> {
    ensure!(
        shared.lm_head.len() == config.vocab_size * HIDDEN,
        "the LM head has {} elements, expected {} x {HIDDEN}",
        shared.lm_head.len(),
        config.vocab_size
    );
    Ok(())
}

fn compute_dflash2_mask_embed(
    stream: &Arc<CudaStream>,
    kernels: &DraftKernels,
    shared: SharedWeights<'_>,
    mask_token: usize,
) -> anyhow::Result<CudaSlice<bf16>> {
    let scratch = ScratchPool::new(stream)?;
    let mask = scratch.clone_htod(&[i32::try_from(mask_token)?])?;
    let mut rows = scratch.alloc_zeros::<bf16>(BLOCK * HIDDEN)?;
    let unused = scratch.alloc_zeros::<bf16>(HIDDEN)?;
    kernels.block_input(
        stream,
        &*mask,
        shared.embed,
        shared.embed_norm,
        &unused,
        &mut rows,
        EPS,
    )?;
    let mut mask_embed = stream.alloc_zeros::<bf16>(HIDDEN)?;
    stream.memcpy_dtod(&rows.slice(..HIDDEN), &mut mask_embed)?;
    Ok(mask_embed)
}
