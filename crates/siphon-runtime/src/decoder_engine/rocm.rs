//! Live native AMD ROCm / HIP [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs any dense GQA/MHA or MoE [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`,
//! `Gemma 2/3`, `Mistral`, `Muse Glimmer 1.5`) in `W4A16_NVFP4` or `BF16` weights on AMD RDNA 4
//! (`gfx1201`, RX 9070 XT) via Laminar's canonical HIP C++ kernels and `laminar-runtime::rocm`
//! (`libamdhip64.so` + `libhiprtc.so` dynamic loading, zero compile-time ROCm deps):
//! - `547+ GB/s` vectorized `wave32` ModelOpt NVFP4 W4A16 decode GEMV (`0 B` spills)
//! - `50.4 TFLOPS` NVFP4 W4A16 BF16 WMMA & `60.4 TFLOPS` NVFP4 W4A8 FP8 WMMA prefill (`gfx1201`)
//! - `43.3 TFLOPS` dense BF16 WMMA GEMM
//! - Hybrid BF16 SWA / unit-scale NVFP4 global KV cache (Split-K FlashDecoding)
//! - Persistent `.hsaco` disk caching via `KernelCache`

use std::{collections::HashMap, ffi::c_void, path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::rocm::{CapturedHipGraph, HipDevicePtr, HipFunction, RocmRuntime};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, MoeActivation, PosEncSpec, QkNormSpec,
    RouterKind,
};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, CanonicalWeightPrecision,
    TargetArch, canonical_bundle_spec_for_generic_decoder_with_options,
    emit_canonical_decoder_rocm_source,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageInput, StageRange,
        apply_rope_and_kv_append_host, bf16_logits_to_f32_host, cpu::sigmoid_bias_grouped_topk_cpu,
        detect_loaded_weight_precisions, is_plus_one_norm, norm_plus_one_flag, run_gqa_attn_host,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer, GenericAttnWeights, GenericDenseFfnWeights, GenericFfnWeights,
        GenericLayerWeights, GenericMixerWeights, GenericMoeWeights, LinearWeight, Nvfp4Linear,
        StackedExpertWeights,
    },
    weight_loader::{DeviceAllocator, HostEmbedTable},
};

use super::common::{
    AttnGeom, DecoderDimSummary, DecoderScratchSizes, LoadedDecoderWeights, decoder_weight_bytes,
    load_and_validate_dense_gqa_spec, load_decoder_core_weights, need_sep_mlp,
    open_decoder_checkpoint, resolve_prefill_chunk, resolve_stage,
};

/// Maximum concurrent request slots supported by [`RocmDecoderBackend`].
pub const MAX_GENERIC_ROCM_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Maximum Split-K partitions for ROCm decode attention.
const MAX_ROCM_ATTN_SPLITS: u32 = 16;

#[inline]
const fn bucketed_rocm_attn_splits(pos0: usize) -> u32 {
    if pos0 < 128 {
        1
    } else if pos0 < 1024 {
        8
    } else {
        MAX_ROCM_ATTN_SPLITS
    }
}

// ============================================================================
// RAII ROCm Device Buffer & Allocator
// ============================================================================

/// RAII device VRAM allocation owned by a shared [`RocmRuntime`].
pub struct RocmBuffer {
    rt: Arc<RocmRuntime>,
    ptr: HipDevicePtr,
    len: usize,
}

impl RocmBuffer {
    fn alloc_zeros(rt: &Arc<RocmRuntime>, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let ptr = rt.alloc(alloc_bytes)?;
        if let Err(e) = rt.memset_zero(ptr, alloc_bytes) {
            // SAFETY: `ptr` was just allocated and is unused.
            unsafe {
                let _ = rt.free(ptr);
            }
            return Err(e);
        }
        Ok(Self {
            rt: Arc::clone(rt),
            ptr,
            len: bytes,
        })
    }

    fn upload_bytes(rt: &Arc<RocmRuntime>, bytes: &[u8]) -> Result<Self> {
        let alloc_bytes = bytes.len().max(16);
        let ptr = rt.alloc(alloc_bytes)?;
        if !bytes.is_empty()
            && let Err(e) = rt.copy_htod(ptr, bytes)
        {
            // SAFETY: `ptr` was just allocated and is unused.
            unsafe {
                let _ = rt.free(ptr);
            }
            return Err(e);
        }
        Ok(Self {
            rt: Arc::clone(rt),
            ptr,
            len: bytes.len(),
        })
    }

    #[inline]
    const fn ptr(&self) -> HipDevicePtr {
        self.ptr
    }

    #[inline]
    const fn ptr_at(&self, byte_offset: usize) -> HipDevicePtr {
        self.ptr + byte_offset as u64
    }
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `self.ptr` is exclusively owned by this `RocmBuffer` and freed on drop.
            unsafe {
                let _ = self.rt.free(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

impl DeviceBuffer for RocmBuffer {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len
    }
}

struct RocmAllocator {
    rt: Arc<RocmRuntime>,
}

impl DeviceAllocator for RocmAllocator {
    type Buf = RocmBuffer;

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        RocmBuffer::upload_bytes(&self.rt, bytes)
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        RocmBuffer::alloc_zeros(&self.rt, bytes)
    }
}

// ============================================================================
// Ergonomic HIP Kernel Argument Packing
// ============================================================================

#[derive(Clone, Copy)]
enum HipArg {
    Ptr(HipDevicePtr),
    U32(u32),
    I32(i32),
    F32(f32),
}

#[derive(Default)]
struct HipArgs {
    storage: Vec<HipArg>,
}

impl HipArgs {
    #[inline]
    fn ptr(&mut self, p: HipDevicePtr) -> &mut Self {
        self.storage.push(HipArg::Ptr(p));
        self
    }

    #[inline]
    fn u32(&mut self, v: u32) -> &mut Self {
        self.storage.push(HipArg::U32(v));
        self
    }

    #[inline]
    fn i32(&mut self, v: i32) -> &mut Self {
        self.storage.push(HipArg::I32(v));
        self
    }

    #[inline]
    fn f32(&mut self, v: f32) -> &mut Self {
        self.storage.push(HipArg::F32(v));
        self
    }

    /// Launches `func` on `rt` with the packed arguments.
    ///
    /// # Safety
    /// Argument order, types, and buffer lifetimes must match `func`'s HIP C++ signature.
    unsafe fn launch(
        &mut self,
        rt: &RocmRuntime,
        func: HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<()> {
        let mut ptrs: Vec<*mut c_void> = self
            .storage
            .iter_mut()
            .map(|a| match a {
                HipArg::Ptr(p) => std::ptr::from_mut(p).cast::<c_void>(),
                HipArg::U32(v) => std::ptr::from_mut(v).cast::<c_void>(),
                HipArg::I32(v) => std::ptr::from_mut(v).cast::<c_void>(),
                HipArg::F32(v) => std::ptr::from_mut(v).cast::<c_void>(),
            })
            .collect();
        // SAFETY: `self.storage` remains pinned in place until `launch_raw` returns.
        unsafe { rt.launch_raw(func, grid, block, 0, &mut ptrs) }
    }
}

// ============================================================================
// Compiled Canonical ROCm Kernels & KV Cache
// ============================================================================

struct Nvfp4RocmKernels {
    gemv_nvfp4: HipFunction,
    gemv_nvfp4_qkvg: HipFunction,
    gemv_nvfp4_gate_up_swiglu: HipFunction,
    gemm_nvfp4: HipFunction,
    gemm_nvfp4_qkvg: HipFunction,
    gemm_nvfp4_gate_up_swiglu: HipFunction,
    gemm_nvfp4_prefill: HipFunction,
    gemm_nvfp4_prefill_qkvg: HipFunction,
    gemm_nvfp4_prefill_gate_up_swiglu: HipFunction,
    lm_head_nvfp4: HipFunction,
}

struct W4a8RocmKernels {
    quant_act_fp8_e4m3: HipFunction,
    gemm_nvfp4_w4a8_prefill: HipFunction,
    gemm_nvfp4_w4a8_prefill_qkvg: HipFunction,
    gemm_nvfp4_w4a8_prefill_gate_up_swiglu: HipFunction,
}

struct GenericRocmKernels {
    rmsnorm_bf16: HipFunction,
    post_norm_add_rmsnorm: HipFunction,
    swiglu_bf16: HipFunction,
    relu2_bf16: HipFunction,
    add_inplace_bf16: HipFunction,
    argmax_f32: HipFunction,
    gemm_bf16: Option<HipFunction>,
    nvfp4: Option<Nvfp4RocmKernels>,
    w4a8: Option<W4a8RocmKernels>,
    qk_norm_rope_kv_bf16: Option<HipFunction>,
    qk_norm_kv_nvfp4: Option<HipFunction>,
    qk_norm_rope_kv_bf16_batched: Option<HipFunction>,
    qk_norm_kv_nvfp4_batched: Option<HipFunction>,
    gqa_attn_bf16: Option<HipFunction>,
    gqa_attn_bf16_splitk: Option<HipFunction>,
    gqa_attn_bf16_batched: Option<HipFunction>,
    gqa_attn_bf16_batched_splitk: Option<HipFunction>,
    gqa_attn_nvfp4_splitk: Option<HipFunction>,
    gqa_attn_nvfp4_splitk_batched: Option<HipFunction>,
    gqa_attn_splitk_reduce: Option<HipFunction>,
    router_gemm_bf16_f32: Option<HipFunction>,
    moe_router_sigmoid_bias: Option<HipFunction>,
    moe_router_softmax: Option<HipFunction>,
    moe_bf16_w1_relu2: Option<HipFunction>,
    moe_nvfp4_w1_relu2: Option<HipFunction>,
    moe_bf16_down_combine: Option<HipFunction>,
    moe_nvfp4_w2_combine: Option<HipFunction>,
}

// SAFETY: `HipFunction` handles belong to the loaded module owned by `RocmRuntime` and are safe to
// move across host threads along with `Arc<RocmRuntime>`.
unsafe impl Send for GenericRocmKernels {}
unsafe impl Sync for GenericRocmKernels {}

impl GenericRocmKernels {
    fn compile(rt: &mut RocmRuntime, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let src = emit_canonical_decoder_rocm_source(bundle_spec, TargetArch::RocmGfx1201)
            .context("emitting canonical ROCm/HIP decoder bundle from laminar-core")?;
        let (module, _kind) = rt
            .compile_and_load_source("canonical_decoder_rocm", &src, TargetArch::RocmGfx1201, &[])
            .context("compiling and loading canonical ROCm/HIP decoder .hsaco")?;

        let selected: std::collections::BTreeSet<&'static str> =
            bundle_spec.selected_kernel_names().into_iter().collect();
        let req = |name: &str| rt.get_function(module, name);
        let opt = |name: &str| -> Result<Option<HipFunction>> {
            if selected.contains(name) {
                Ok(Some(rt.get_function(module, name)?))
            } else {
                Ok(None)
            }
        };

        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);
        let has_w4a8 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A8);
        let has_bf16 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16);
        let has_moe = bundle_spec.moe != CanonicalMoeKind::None;

        let nvfp4 = if has_nvfp4 {
            Some(Nvfp4RocmKernels {
                gemv_nvfp4: req("laminar_gemv_nvfp4_bf16")?,
                gemv_nvfp4_qkvg: req("laminar_gemv_nvfp4_qkvg_bf16")?,
                gemv_nvfp4_gate_up_swiglu: req("laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4: req("laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_qkvg: req("laminar_gemm_nvfp4_qkvg_bf16")?,
                gemm_nvfp4_gate_up_swiglu: req("laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill: req("laminar_gemm_nvfp4_prefill_bf16")?,
                gemm_nvfp4_prefill_qkvg: req("laminar_gemm_nvfp4_prefill_qkvg_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: req(
                    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4: req("laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let w4a8 = if has_w4a8 {
            Some(W4a8RocmKernels {
                quant_act_fp8_e4m3: req("laminar_quant_act_fp8_e4m3")?,
                gemm_nvfp4_w4a8_prefill: req("laminar_gemm_nvfp4_w4a8_prefill_bf16")?,
                gemm_nvfp4_w4a8_prefill_qkvg: req("laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a8_prefill_gate_up_swiglu: req(
                    "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
                )?,
            })
        } else {
            None
        };

        Ok(Self {
            rmsnorm_bf16: req("laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: req("laminar_post_norm_add_rmsnorm_bf16")?,
            swiglu_bf16: req("laminar_swiglu_bf16")?,
            relu2_bf16: req("laminar_relu2_bf16")?,
            add_inplace_bf16: req("laminar_add_inplace_bf16")?,
            argmax_f32: req("laminar_argmax_f32")?,
            gemm_bf16: if has_bf16 {
                Some(req("laminar_gemm_bf16")?)
            } else {
                None
            },
            nvfp4,
            w4a8,
            qk_norm_rope_kv_bf16: opt("laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: opt("laminar_qk_norm_kv_append_nvfp4")?,
            qk_norm_rope_kv_bf16_batched: opt("laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: opt("laminar_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16: opt("laminar_gqa_attn_bf16")?,
            gqa_attn_bf16_splitk: opt("laminar_gqa_attn_bf16_splitk")?,
            gqa_attn_bf16_batched: opt("laminar_gqa_attn_bf16_batched")?,
            gqa_attn_bf16_batched_splitk: opt("laminar_gqa_attn_bf16_batched_splitk")?,
            gqa_attn_nvfp4_splitk: opt("laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_nvfp4_splitk_batched: opt("laminar_gqa_attn_nvfp4_splitk_batched")?,
            gqa_attn_splitk_reduce: opt("laminar_gqa_attn_splitk_reduce")?,
            router_gemm_bf16_f32: if has_moe {
                Some(req("laminar_moe_router_gemm_bf16_f32")?)
            } else {
                None
            },
            moe_router_sigmoid_bias: opt("laminar_moe_router_sigmoid_bias_topk")?,
            moe_router_softmax: opt("laminar_moe_router_softmax_topk")?,
            moe_bf16_w1_relu2: opt("laminar_moe_bf16_w1_relu2")?,
            moe_nvfp4_w1_relu2: opt("laminar_moe_nvfp4_w1_relu2")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            moe_nvfp4_w2_combine: opt("laminar_moe_nvfp4_w2_combine")?,
        })
    }
}

enum RocmLayerKv {
    None,
    SwaBf16(Vec<(RocmBuffer, RocmBuffer)>),
    GlobalBf16 {
        k: RocmBuffer,
        v: RocmBuffer,
    },
    GlobalNvfp4 {
        k_u8: RocmBuffer,
        k_sc: RocmBuffer,
        v_u8: RocmBuffer,
        v_sc: RocmBuffer,
    },
}

struct HostQkNorms {
    q_norm: Option<Vec<u8>>,
    k_norm: Option<Vec<u8>>,
}

// ============================================================================
// RocmDecoderBackend
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RocmDecodeGraphKey {
    slot: usize,
    global_base: usize,
    global_limit: usize,
    n_splits_global: u32,
    compute_logits: bool,
    run_argmax: bool,
}

/// Live native AMD ROCm / HIP backend for [`GenericDecoderEngine`].
pub struct RocmDecoderBackend {
    rt: Arc<RocmRuntime>,
    spec: DecoderArchSpec,
    stage: StageRange,
    kv_mode: DecoderKvMode,
    kernels: GenericRocmKernels,
    embed_tokens: Option<HostEmbedTable>,
    layers: Vec<GenericLayerWeights<RocmBuffer>>,
    host_qk_norms: Vec<HostQkNorms>,
    final_norm: Option<RocmBuffer>,
    lm_head: Option<LinearWeight<RocmBuffer>>,
    total_weight_bytes: usize,
    capacity: usize,
    max_chunk: usize,
    swa_slot_bytes: usize,
    kv_caches: Vec<RocmLayerKv>,
    residual: RocmBuffer,
    normed: RocmBuffer,
    act_fp8: RocmBuffer,
    act_fp8_scale: RocmBuffer,
    q_buf: RocmBuffer,
    k_buf: RocmBuffer,
    v_buf: RocmBuffer,
    gate_buf: RocmBuffer,
    attn_out: RocmBuffer,
    attn_part_o: RocmBuffer,
    attn_part_ml: RocmBuffer,
    sub_out: RocmBuffer,
    mlp_gate_buf: RocmBuffer,
    mlp_up_buf: RocmBuffer,
    mlp_act: RocmBuffer,
    moe_router_logits: RocmBuffer,
    moe_topk_ids: RocmBuffer,
    moe_topk_weights: RocmBuffer,
    moe_expert_hidden: RocmBuffer,
    moe_shared_out: RocmBuffer,
    logits_bf16: RocmBuffer,
    logits_f32: RocmBuffer,
    host_logits_f32: Vec<f32>,
    argmax_ids: RocmBuffer,
    batch_pos_ids: RocmBuffer,
    batch_slot_offsets: RocmBuffer,
    host_embed_scratch: Vec<u8>,
    host_pos_bytes: [u8; MAX_GENERIC_ROCM_BATCH * 4],
    host_off_bytes: [u8; MAX_GENERIC_ROCM_BATCH * 4],
    decode_graphs: HashMap<RocmDecodeGraphKey, CapturedHipGraph>,
    can_use_decode_graph: bool,
    use_w4a8_prefill: bool,
}

impl Drop for RocmDecoderBackend {
    fn drop(&mut self) {
        let _ = self.rt.sync();
        for (_, graph) in self.decode_graphs.drain() {
            self.rt.destroy_graph(graph);
        }
    }
}

/// Complete native AMD ROCm / HIP runtime for any dense or MoE [`DecoderArchSpec`] checkpoint.
pub type GenericRocmDecoderModel = GenericDecoderEngine<RocmDecoderBackend>;

impl GenericRocmDecoderModel {
    /// Auto-detects `config.json`, loads weights (`NVFP4` or `BF16`), allocates KV caches, and
    /// constructs a ready-to-run [`GenericRocmDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json` and loads a ROCm/HIP decoder according to `opts`.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_ROCM_BATCH);
        let backend = RocmDecoderBackend::load_with_options(model_dir.as_ref(), opts)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

impl RocmDecoderBackend {
    /// Loads a Hugging Face checkpoint onto an AMD ROCm GPU driven by `config.json`.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a Hugging Face checkpoint (or pipeline stage) onto an AMD ROCm GPU according to `opts`.
    #[expect(
        clippy::too_many_lines,
        reason = "loads DecoderArchSpec, compiles canonical HIP bundle, uploads weights, and allocates KV + scratch"
    )]
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let spec = load_and_validate_dense_gqa_spec(model_dir)?;
        let stage = resolve_stage(&spec, opts.stage)?;
        ensure!(
            opts.dflash_dir.is_none() || stage.is_full(),
            "DFlash-2 speculative drafter requires a full single-stage model"
        );

        let dev_id = if opts.device_ordinal == 0 {
            None
        } else {
            Some(i32::try_from(opts.device_ordinal).context("ROCm device_ordinal out of range")?)
        };
        let mut rt = RocmRuntime::new(dev_id).context("initializing AMD ROCm HIP runtime")?;
        let (index, scheme) = open_decoder_checkpoint(model_dir, &spec)?;

        let h = spec.hidden;
        let embed_tokens = if stage.has_embed {
            Some(HostEmbedTable::load(
                &index,
                &scheme.embed_name(),
                spec.vocab,
                h,
            )?)
        } else {
            None
        };

        let kv_mode = opts.kv_mode;
        let dims = DecoderDimSummary::from_spec_range(&spec, stage, kv_mode);

        // Compile canonical HIP kernel bundle BEFORE wrapping `rt` in `Arc`.
        let mut bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            true,
            true,
            if dims.has_nvfp4_kv {
                CanonicalKvPrecision::HybridBf16Nvfp4
            } else {
                CanonicalKvPrecision::Bf16
            },
            true,
            true,
            false,
            false,
        );
        if bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16)
            && !bundle_spec
                .weight_precisions
                .contains(&CanonicalWeightPrecision::Nvfp4W4A8)
        {
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A8);
        }
        if !bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Bf16)
        {
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Bf16);
        }
        if !bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16)
        {
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A16);
            bundle_spec
                .weight_precisions
                .push(CanonicalWeightPrecision::Nvfp4W4A8);
        }
        let kernels = GenericRocmKernels::compile(&mut rt, &bundle_spec)?;
        let rt = Arc::new(rt);
        let alloc = RocmAllocator {
            rt: Arc::clone(&rt),
        };

        let LoadedDecoderWeights {
            layers,
            final_norm,
            lm_head,
        } = load_decoder_core_weights(&index, &alloc, &spec, &scheme, stage)?;
        let (_has_nvfp4, has_bf16) = detect_loaded_weight_precisions(&layers, lm_head.as_ref());
        let total_weight_bytes =
            decoder_weight_bytes(0, &layers, final_norm.as_ref(), lm_head.as_ref());

        // Retain host copies of per-head QK-norm weights for any host-fallback attention path.
        let mut host_qk_norms = Vec::with_capacity(layers.len());
        for lw in &layers {
            let (qn, kn) = if let GenericMixerWeights::GqaAttn(ref a) = lw.mixer {
                let q = if let Some(ref b) = a.q_norm {
                    let mut v = vec![0u8; b.byte_len()];
                    rt.copy_dtoh(&mut v, b.ptr())?;
                    Some(v)
                } else {
                    None
                };
                let k = if let Some(ref b) = a.k_norm {
                    let mut v = vec![0u8; b.byte_len()];
                    rt.copy_dtoh(&mut v, b.ptr())?;
                    Some(v)
                } else {
                    None
                };
                (q, k)
            } else {
                (None, None)
            };
            host_qk_norms.push(HostQkNorms {
                q_norm: qn,
                k_norm: kn,
            });
        }

        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_ROCM_BATCH);
        let capacity = opts.capacity.max(1);
        let max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, capacity, true);
        let swa_ring_cap = if dims.max_window > 0 {
            dims.max_window + siphon::SWA_RING_EXTRA
        } else {
            0
        };
        let swa_slot_bytes = swa_ring_cap * dims.max_kv_w * 2;

        // Allocate per-layer KV caches.
        let mut kv_caches = Vec::with_capacity(layers.len());
        for layer_spec in &spec.layers[stage.start_layer..stage.end_layer] {
            match layer_spec.mixer {
                MixerSpec::GqaAttn {
                    n_kv,
                    head_dim,
                    window: Some(w),
                    ..
                } => {
                    let ring_cap = w + siphon::SWA_RING_EXTRA;
                    let slot_bytes = ring_cap * n_kv * head_dim * 2;
                    let mut slots = Vec::with_capacity(max_batch);
                    for _ in 0..max_batch {
                        slots.push((
                            RocmBuffer::alloc_zeros(&rt, slot_bytes)?,
                            RocmBuffer::alloc_zeros(&rt, slot_bytes)?,
                        ));
                    }
                    kv_caches.push(RocmLayerKv::SwaBf16(slots));
                }
                MixerSpec::GqaAttn {
                    n_kv,
                    head_dim,
                    window: None,
                    ..
                } => {
                    let total_tokens = capacity * max_batch;
                    if super::common::is_layer_nvfp4_kv(&layer_spec.mixer, kv_mode) {
                        let q_bytes = total_tokens * n_kv * (head_dim / 2);
                        let s_bytes = total_tokens * n_kv * (head_dim / 16);
                        kv_caches.push(RocmLayerKv::GlobalNvfp4 {
                            k_u8: RocmBuffer::alloc_zeros(&rt, q_bytes)?,
                            k_sc: RocmBuffer::alloc_zeros(&rt, s_bytes)?,
                            v_u8: RocmBuffer::alloc_zeros(&rt, q_bytes)?,
                            v_sc: RocmBuffer::alloc_zeros(&rt, s_bytes)?,
                        });
                    } else {
                        let kv_bytes = total_tokens * n_kv * head_dim * 2;
                        kv_caches.push(RocmLayerKv::GlobalBf16 {
                            k: RocmBuffer::alloc_zeros(&rt, kv_bytes)?,
                            v: RocmBuffer::alloc_zeros(&rt, kv_bytes)?,
                        });
                    }
                }
                MixerSpec::None => kv_caches.push(RocmLayerKv::None),
                ref other => bail!("RocmDecoderBackend does not yet support mixer {other:?}"),
            }
        }

        let scratch = DecoderScratchSizes::from_dims(
            &spec,
            &dims,
            max_chunk,
            need_sep_mlp(&layers),
            has_bf16,
            stage.has_lm_head,
            16,
        );
        let act_k_max = h.max(dims.max_q_w).max(dims.max_inter).max(16);
        let part_o_bytes = (max_chunk
            * dims.max_n_q.max(1)
            * MAX_ROCM_ATTN_SPLITS as usize
            * dims.max_hd.max(1)
            * 4)
        .max(16);
        let part_ml_bytes =
            (max_chunk * dims.max_n_q.max(1) * MAX_ROCM_ATTN_SPLITS as usize * 8).max(16);

        let use_w4a8_prefill = std::env::var("SIPHON_ROCM_NO_W4A8").as_deref() != Ok("1");
        let graph_enabled = std::env::var("SIPHON_ROCM_NO_GRAPH").as_deref() != Ok("1");
        let can_use_decode_graph = graph_enabled
            && kernels.qk_norm_rope_kv_bf16_batched.is_some()
            && kernels.gqa_attn_bf16_batched.is_some()
            && (!dims.has_nvfp4_kv
                || (kernels.qk_norm_kv_nvfp4_batched.is_some()
                    && kernels.gqa_attn_nvfp4_splitk_batched.is_some()
                    && kernels.gqa_attn_splitk_reduce.is_some()))
            && (!stage.has_lm_head || matches!(lm_head, Some(LinearWeight::Nvfp4(_))))
            && spec.layers[stage.start_layer..stage.end_layer]
                .iter()
                .all(|lspec| {
                    let mixer_ok = match &lspec.mixer {
                        MixerSpec::None => true,
                        MixerSpec::GqaAttn {
                            head_dim,
                            pos_enc,
                            qk_norm,
                            ..
                        } => {
                            *head_dim <= 512
                                && matches!(qk_norm, QkNormSpec::Weightless { .. })
                                && !matches!(
                                    pos_enc,
                                    PosEncSpec::Rope {
                                        partial_rotary_factor,
                                        ..
                                    } if (partial_rotary_factor - 1.0).abs() > 1e-6
                                )
                        }
                        _ => false,
                    };
                    let ffn_ok = !matches!(
                        lspec.ffn,
                        Some(FfnSpec::Moe {
                            router: RouterKind::SigmoidBias { n_group, .. },
                            ..
                        }) if n_group > 1
                    );
                    mixer_ok && ffn_ok
                });

        eprintln!(
            "[generic-rocm] loaded {} (layers {}..{}/{}, {}, {:.2} GiB weights, {:.1} MiB embed, hip_graph={}) in {:.2}s",
            spec.arch_name,
            stage.start_layer,
            stage.end_layer,
            stage.total_layers,
            rt.device_name(),
            total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_tokens
                .as_ref()
                .map_or(0.0, |e| e.host_byte_len() as f64 / (1024.0 * 1024.0)),
            if can_use_decode_graph { "on" } else { "off" },
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            rt: Arc::clone(&rt),
            spec,
            stage,
            kv_mode,
            kernels,
            embed_tokens,
            layers,
            host_qk_norms,
            final_norm,
            lm_head,
            total_weight_bytes,
            capacity,
            max_chunk,
            swa_slot_bytes,
            kv_caches,
            residual: RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?,
            normed: RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?,
            act_fp8: RocmBuffer::alloc_zeros(&rt, (max_chunk * act_k_max).max(16))?,
            act_fp8_scale: RocmBuffer::alloc_zeros(&rt, (max_chunk * 4).max(16))?,
            q_buf: RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?,
            k_buf: RocmBuffer::alloc_zeros(&rt, scratch.kv_bytes)?,
            v_buf: RocmBuffer::alloc_zeros(&rt, scratch.kv_bytes)?,
            gate_buf: RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?,
            attn_out: RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?,
            attn_part_o: RocmBuffer::alloc_zeros(&rt, part_o_bytes)?,
            attn_part_ml: RocmBuffer::alloc_zeros(&rt, part_ml_bytes)?,
            sub_out: RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?,
            mlp_gate_buf: RocmBuffer::alloc_zeros(&rt, scratch.mlp_sep_bytes)?,
            mlp_up_buf: RocmBuffer::alloc_zeros(&rt, scratch.mlp_sep_bytes)?,
            mlp_act: RocmBuffer::alloc_zeros(&rt, scratch.mlp_act_bytes)?,
            moe_router_logits: RocmBuffer::alloc_zeros(&rt, scratch.moe_router_logits_bytes)?,
            moe_topk_ids: RocmBuffer::alloc_zeros(&rt, scratch.moe_topk_bytes)?,
            moe_topk_weights: RocmBuffer::alloc_zeros(&rt, scratch.moe_topk_bytes)?,
            moe_expert_hidden: RocmBuffer::alloc_zeros(&rt, scratch.moe_expert_hidden_bytes)?,
            moe_shared_out: RocmBuffer::alloc_zeros(&rt, scratch.moe_shared_bytes)?,
            logits_bf16: RocmBuffer::alloc_zeros(&rt, scratch.logits_bf16_bytes)?,
            logits_f32: RocmBuffer::alloc_zeros(&rt, scratch.logits_f32_bytes)?,
            host_logits_f32: Vec::new(),
            argmax_ids: RocmBuffer::alloc_zeros(&rt, (scratch.logit_rows * 4).max(16))?,
            batch_pos_ids: RocmBuffer::alloc_zeros(&rt, (MAX_GENERIC_ROCM_BATCH * 4).max(16))?,
            batch_slot_offsets: RocmBuffer::alloc_zeros(&rt, (MAX_GENERIC_ROCM_BATCH * 4).max(16))?,
            host_embed_scratch: vec![0u8; scratch.hidden_bytes],
            host_pos_bytes: [0u8; MAX_GENERIC_ROCM_BATCH * 4],
            host_off_bytes: [0u8; MAX_GENERIC_ROCM_BATCH * 4],
            decode_graphs: HashMap::new(),
            can_use_decode_graph,
            use_w4a8_prefill,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "RMSNorm HIP kernel ABI")]
    fn launch_rmsnorm(
        &self,
        x: HipDevicePtr,
        w: HipDevicePtr,
        y: HipDevicePtr,
        eps: f32,
        dim: usize,
        rows: usize,
        plus_one: u32,
    ) -> Result<()> {
        let mut a = HipArgs::default();
        a.ptr(x)
            .ptr(w)
            .ptr(y)
            .f32(eps)
            .u32(dim as u32)
            .u32(rows as u32)
            .u32(plus_one);
        // SAFETY: Matches `laminar_rmsnorm_bf16` BlockIr ABI.
        unsafe {
            a.launch(
                &self.rt,
                self.kernels.rmsnorm_bf16,
                [rows as u32, 1, 1],
                [256, 1, 1],
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused post-norm add + next-norm HIP kernel ABI"
    )]
    fn launch_post_norm_add_rmsnorm(
        &self,
        residual: HipDevicePtr,
        sub_out: HipDevicePtr,
        w_post: HipDevicePtr,
        w_next: HipDevicePtr,
        out_normed: HipDevicePtr,
        post_eps: f32,
        next_eps: f32,
        dim: usize,
        rows: usize,
        do_next: u32,
    ) -> Result<()> {
        let mut a = HipArgs::default();
        a.ptr(residual)
            .ptr(sub_out)
            .ptr(w_post)
            .ptr(w_next)
            .ptr(out_normed)
            .f32(post_eps)
            .f32(next_eps)
            .u32(dim as u32)
            .u32(rows as u32)
            .u32(do_next);
        // SAFETY: Matches `laminar_post_norm_add_rmsnorm_bf16` BlockIr ABI.
        unsafe {
            a.launch(
                &self.rt,
                self.kernels.post_norm_add_rmsnorm,
                [rows as u32, 1, 1],
                [256, 1, 1],
            )
        }
    }

    fn launch_add_inplace(
        &self,
        a_ptr: HipDevicePtr,
        b_ptr: HipDevicePtr,
        n_elems: usize,
    ) -> Result<()> {
        let n = n_elems as u32;
        let mut a = HipArgs::default();
        a.ptr(a_ptr).ptr(b_ptr).u32(n);
        // SAFETY: Matches `laminar_add_inplace_bf16` BlockIr ABI.
        unsafe {
            a.launch(
                &self.rt,
                self.kernels.add_inplace_bf16,
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
            )
        }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard GEMM/linear notation (x, y, m, n, k)"
    )]
    fn launch_linear(
        &self,
        x: HipDevicePtr,
        weight: &LinearWeight<RocmBuffer>,
        y: HipDevicePtr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match weight {
            LinearWeight::Bf16 { w, .. } => {
                let func = self
                    .kernels
                    .gemm_bf16
                    .context("BF16 linear requires laminar_gemm_bf16")?;
                let mut a = HipArgs::default();
                a.ptr(x)
                    .ptr(w.ptr())
                    .ptr(y)
                    .u32(m as u32)
                    .u32(n as u32)
                    .u32(k as u32);
                // SAFETY: Matches `laminar_gemm_bf16` ROCm 64x64 WMMA ABI.
                unsafe {
                    a.launch(
                        &self.rt,
                        func,
                        [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
                        [128, 1, 1],
                    )
                }
            }
            LinearWeight::Nvfp4(w) => self.launch_nvfp4_linear(x, w, y, m),
            other => bail!(
                "RocmDecoderBackend does not yet execute linear weight {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard GEMM/linear notation (x, w, y, m)"
    )]
    fn launch_nvfp4_linear(
        &self,
        x: HipDevicePtr,
        w: &Nvfp4Linear<RocmBuffer>,
        y: HipDevicePtr,
        m: usize,
    ) -> Result<()> {
        let nv = self
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 linear requires NVFP4 ROCm kernels")?;
        if m == 1 {
            let mut a = HipArgs::default();
            a.ptr(x)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y)
                .f32(w.gs2)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemv_nvfp4_bf16` (4 rows/CTA, 128 threads).
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemv_nvfp4,
                    [(w.out_dim as u32).div_ceil(4), 1, 1],
                    [128, 1, 1],
                )
            }
        } else if m >= 64
            && self.use_w4a8_prefill
            && let Some(w4a8) = self.kernels.w4a8.as_ref()
        {
            self.launch_quant_act_fp8(x, m, w.in_dim)?;
            let mut a = HipArgs::default();
            a.ptr(self.act_fp8.ptr())
                .ptr(self.act_fp8_scale.ptr())
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_bf16` (128x128 FP8 WMMA, 256 threads).
            unsafe {
                a.launch(
                    &self.rt,
                    w4a8.gemm_nvfp4_w4a8_prefill,
                    [
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ],
                    [256, 1, 1],
                )
            }
        } else if m >= 64 {
            let mut a = HipArgs::default();
            a.ptr(x)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_prefill_bf16` (128x128 BF16 WMMA, 256 threads).
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemm_nvfp4_prefill,
                    [
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ],
                    [256, 1, 1],
                )
            }
        } else {
            let mut a = HipArgs::default();
            a.ptr(x)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_bf16` (64x64 BF16 WMMA, 128 threads).
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemm_nvfp4,
                    [(w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
                    [128, 1, 1],
                )
            }
        }
    }

    fn launch_quant_act_fp8(&self, x: HipDevicePtr, m: usize, k: usize) -> Result<()> {
        let w4a8 = self
            .kernels
            .w4a8
            .as_ref()
            .context("FP8 activation quant requires W4A8 kernels")?;
        let mut a = HipArgs::default();
        a.ptr(x)
            .ptr(self.act_fp8.ptr())
            .ptr(self.act_fp8_scale.ptr())
            .u32(m as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_quant_act_fp8_e4m3` BlockIr ABI.
        unsafe {
            a.launch(
                &self.rt,
                w4a8.quant_act_fp8_e4m3,
                [m as u32, 1, 1],
                [256, 1, 1],
            )
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fused QKVG across M=1 GEMV, W4A8/W4A16 prefill, small-M WMMA, and unfused fallback"
    )]
    fn launch_qkv_projections(
        &self,
        attn: &GenericAttnWeights<RocmBuffer>,
        g: AttnGeom,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let q_w = g.n_q * g.head_dim;
        let kv_w = g.n_kv * g.head_dim;
        if let (
            LinearWeight::Nvfp4(wq),
            LinearWeight::Nvfp4(wk),
            LinearWeight::Nvfp4(wv),
            Some(LinearWeight::Nvfp4(wg)),
            Some(nv),
        ) = (
            &attn.q_proj,
            &attn.k_proj,
            &attn.v_proj,
            attn.attn_gate_proj.as_ref(),
            self.kernels.nvfp4.as_ref(),
        ) {
            if n_toks == 1 {
                let gx = (q_w as u32).div_ceil(4) * 2 + (kv_w as u32).div_ceil(4) * 2;
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(wq.w_u8.ptr())
                    .ptr(wq.sc_u8.ptr())
                    .ptr(wk.w_u8.ptr())
                    .ptr(wk.sc_u8.ptr())
                    .ptr(wv.w_u8.ptr())
                    .ptr(wv.sc_u8.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(self.q_buf.ptr())
                    .ptr(self.k_buf.ptr())
                    .ptr(self.v_buf.ptr())
                    .ptr(self.gate_buf.ptr())
                    .f32(wq.gs2)
                    .f32(wk.gs2)
                    .f32(wv.gs2)
                    .f32(wg.gs2)
                    .u32(q_w as u32)
                    .u32(kv_w as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemv_nvfp4_qkvg_bf16`.
                return unsafe { a.launch(&self.rt, nv.gemv_nvfp4_qkvg, [gx, 1, 1], [128, 1, 1]) };
            } else if n_toks >= 64
                && self.use_w4a8_prefill
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                self.launch_quant_act_fp8(self.normed.ptr(), n_toks, h)?;
                let gx = (q_w as u32).div_ceil(128) * 2 + (kv_w as u32).div_ceil(128) * 2;
                let gy = (n_toks as u32).div_ceil(128);
                let mut a = HipArgs::default();
                a.ptr(self.act_fp8.ptr())
                    .ptr(self.act_fp8_scale.ptr())
                    .ptr(wq.w_u8.ptr())
                    .ptr(wq.sc_u8.ptr())
                    .ptr(wk.w_u8.ptr())
                    .ptr(wk.sc_u8.ptr())
                    .ptr(wv.w_u8.ptr())
                    .ptr(wv.sc_u8.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(self.q_buf.ptr())
                    .ptr(self.k_buf.ptr())
                    .ptr(self.v_buf.ptr())
                    .ptr(self.gate_buf.ptr())
                    .f32(wq.gs2)
                    .f32(wk.gs2)
                    .f32(wv.gs2)
                    .f32(wg.gs2)
                    .u32(n_toks as u32)
                    .u32(q_w as u32)
                    .u32(kv_w as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16`.
                return unsafe {
                    a.launch(
                        &self.rt,
                        w4a8.gemm_nvfp4_w4a8_prefill_qkvg,
                        [gx, gy, 1],
                        [256, 1, 1],
                    )
                };
            } else if n_toks >= 64 {
                let gx = (q_w as u32).div_ceil(128) * 2 + (kv_w as u32).div_ceil(128) * 2;
                let gy = (n_toks as u32).div_ceil(128);
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(wq.w_u8.ptr())
                    .ptr(wq.sc_u8.ptr())
                    .ptr(wk.w_u8.ptr())
                    .ptr(wk.sc_u8.ptr())
                    .ptr(wv.w_u8.ptr())
                    .ptr(wv.sc_u8.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(self.q_buf.ptr())
                    .ptr(self.k_buf.ptr())
                    .ptr(self.v_buf.ptr())
                    .ptr(self.gate_buf.ptr())
                    .f32(wq.gs2)
                    .f32(wk.gs2)
                    .f32(wv.gs2)
                    .f32(wg.gs2)
                    .u32(n_toks as u32)
                    .u32(q_w as u32)
                    .u32(kv_w as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_nvfp4_prefill_qkvg_bf16`.
                return unsafe {
                    a.launch(
                        &self.rt,
                        nv.gemm_nvfp4_prefill_qkvg,
                        [gx, gy, 1],
                        [256, 1, 1],
                    )
                };
            }
            let gx = (q_w as u32).div_ceil(64) * 2 + (kv_w as u32).div_ceil(64) * 2;
            let gy = (n_toks as u32).div_ceil(64);
            let mut a = HipArgs::default();
            a.ptr(self.normed.ptr())
                .ptr(wq.w_u8.ptr())
                .ptr(wq.sc_u8.ptr())
                .ptr(wk.w_u8.ptr())
                .ptr(wk.sc_u8.ptr())
                .ptr(wv.w_u8.ptr())
                .ptr(wv.sc_u8.ptr())
                .ptr(wg.w_u8.ptr())
                .ptr(wg.sc_u8.ptr())
                .ptr(self.q_buf.ptr())
                .ptr(self.k_buf.ptr())
                .ptr(self.v_buf.ptr())
                .ptr(self.gate_buf.ptr())
                .f32(wq.gs2)
                .f32(wk.gs2)
                .f32(wv.gs2)
                .f32(wg.gs2)
                .u32(n_toks as u32)
                .u32(q_w as u32)
                .u32(kv_w as u32)
                .u32(h as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_qkvg_bf16`.
            return unsafe { a.launch(&self.rt, nv.gemm_nvfp4_qkvg, [gx, gy, 1], [128, 1, 1]) };
        }
        self.launch_linear(
            self.normed.ptr(),
            &attn.q_proj,
            self.q_buf.ptr(),
            n_toks,
            q_w,
            h,
        )?;
        self.launch_linear(
            self.normed.ptr(),
            &attn.k_proj,
            self.k_buf.ptr(),
            n_toks,
            kv_w,
            h,
        )?;
        self.launch_linear(
            self.normed.ptr(),
            &attn.v_proj,
            self.v_buf.ptr(),
            n_toks,
            kv_w,
            h,
        )?;
        if let Some(ref wg) = attn.attn_gate_proj {
            self.launch_linear(self.normed.ptr(), wg, self.gate_buf.ptr(), n_toks, q_w, h)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches GPU NVFP4/BF16 GQA attention plus exact host fallback for weighted QK-norm/batched paths"
    )]
    fn run_layer_gqa_attention(
        &self,
        local_l: usize,
        g: AttnGeom,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
    ) -> Result<()> {
        let global_l = self.stage.start_layer + local_l;
        let q_w = g.n_q * g.head_dim;
        let kv_w = g.n_kv * g.head_dim;

        // Use fast GPU path for single-slot (prefill/decode) when QK-norm + RoPE match canonical GPU ABI.
        if let DecoderKvAddressing::SingleSlot {
            slot,
            pos0,
            global_base,
            global_limit,
        } = kv_mode
            && g.head_dim <= 512
            && !matches!(
                self.spec.layers[global_l].mixer,
                MixerSpec::GqaAttn {
                    pos_enc: PosEncSpec::Rope {
                        partial_rotary_factor,
                        ..
                    },
                    ..
                } if (partial_rotary_factor - 1.0).abs() > 1e-6
            )
            && matches!(g.qk_norm, QkNormSpec::Weightless { .. })
        {
            match &self.kv_caches[local_l] {
                RocmLayerKv::GlobalNvfp4 {
                    k_u8,
                    k_sc,
                    v_u8,
                    v_sc,
                } if matches!(g.qk_norm, QkNormSpec::Weightless { .. }) => {
                    let qk_fn = self
                        .kernels
                        .qk_norm_kv_nvfp4
                        .context("missing laminar_qk_norm_kv_append_nvfp4")?;
                    let sk_fn = self
                        .kernels
                        .gqa_attn_nvfp4_splitk
                        .context("missing laminar_gqa_attn_nvfp4_splitk")?;
                    let red_fn = self
                        .kernels
                        .gqa_attn_splitk_reduce
                        .context("missing laminar_gqa_attn_splitk_reduce")?;
                    let tok_off_q = global_base * g.n_kv * (g.head_dim / 2);
                    let tok_off_s = global_base * g.n_kv * (g.head_dim / 16);
                    let eps = g.weightless_eps(self.spec.final_norm.eps);
                    let mut qa = HipArgs::default();
                    qa.ptr(self.q_buf.ptr())
                        .ptr(self.k_buf.ptr())
                        .ptr(self.v_buf.ptr())
                        .ptr(k_u8.ptr_at(tok_off_q))
                        .ptr(k_sc.ptr_at(tok_off_s))
                        .ptr(v_u8.ptr_at(tok_off_q))
                        .ptr(v_sc.ptr_at(tok_off_s))
                        .u32(pos0 as u32)
                        .u32(n_toks as u32)
                        .u32(g.n_q as u32)
                        .u32(g.n_kv as u32)
                        .u32(g.head_dim as u32)
                        .f32(eps);
                    // SAFETY: Matches `laminar_qk_norm_kv_append_nvfp4`.
                    unsafe {
                        qa.launch(
                            &self.rt,
                            qk_fn,
                            [(g.n_q + g.n_kv) as u32, n_toks as u32, 1],
                            [128, 1, 1],
                        )?;
                    }
                    let n_splits = if n_toks == 1 {
                        bucketed_rocm_attn_splits(pos0)
                    } else {
                        1
                    };
                    let mut sa = HipArgs::default();
                    sa.ptr(self.q_buf.ptr())
                        .ptr(k_u8.ptr_at(tok_off_q))
                        .ptr(k_sc.ptr_at(tok_off_s))
                        .ptr(v_u8.ptr_at(tok_off_q))
                        .ptr(v_sc.ptr_at(tok_off_s))
                        .ptr(self.attn_part_o.ptr())
                        .ptr(self.attn_part_ml.ptr())
                        .u32(pos0 as u32)
                        .u32(n_toks as u32)
                        .u32(g.n_q as u32)
                        .u32(g.n_kv as u32)
                        .u32(g.head_dim as u32)
                        .f32(g.scale)
                        .u32(n_splits);
                    // SAFETY: Matches `laminar_gqa_attn_nvfp4_splitk`.
                    unsafe {
                        sa.launch(
                            &self.rt,
                            sk_fn,
                            [g.n_q as u32, n_toks as u32, n_splits],
                            [128, 1, 1],
                        )?;
                    }
                    let mut ra = HipArgs::default();
                    ra.ptr(self.attn_part_o.ptr())
                        .ptr(self.attn_part_ml.ptr())
                        .ptr(self.gate_buf.ptr())
                        .ptr(self.attn_out.ptr())
                        .u32(n_toks as u32)
                        .u32(g.n_q as u32)
                        .u32(g.head_dim as u32)
                        .u32(n_splits)
                        .u32(u32::from(g.output_gate));
                    // SAFETY: Matches `laminar_gqa_attn_splitk_reduce`.
                    unsafe {
                        ra.launch(
                            &self.rt,
                            red_fn,
                            [g.n_q as u32, n_toks as u32, 1],
                            [128, 1, 1],
                        )?;
                    }
                    return Ok(());
                }
                RocmLayerKv::SwaBf16(slots)
                    if matches!(g.qk_norm, QkNormSpec::Weightless { .. }) =>
                {
                    let (kv_k, kv_v) = &slots[slot];
                    let kv_cap = g.window + siphon::SWA_RING_EXTRA;
                    return self.launch_bf16_single_attn(
                        g,
                        kv_k.ptr(),
                        kv_v.ptr(),
                        pos0,
                        n_toks,
                        kv_cap,
                        1,
                    );
                }
                RocmLayerKv::GlobalBf16 { k, v }
                    if matches!(g.qk_norm, QkNormSpec::Weightless { .. }) =>
                {
                    let byte_off = global_base * kv_w * 2;
                    return self.launch_bf16_single_attn(
                        g,
                        k.ptr_at(byte_off),
                        v.ptr_at(byte_off),
                        pos0,
                        n_toks,
                        global_limit,
                        0,
                    );
                }
                _ => {}
            }
        }

        // General host fallback for weighted QK-norm, partial RoPE, or multi-slot indirect batches.
        self.rt.sync()?;
        let mut q_host = vec![0u8; n_toks * q_w * 2];
        let mut k_host = vec![0u8; n_toks * kv_w * 2];
        let mut v_host = vec![0u8; n_toks * kv_w * 2];
        self.rt.copy_dtoh(&mut q_host, self.q_buf.ptr())?;
        self.rt.copy_dtoh(&mut k_host, self.k_buf.ptr())?;
        self.rt.copy_dtoh(&mut v_host, self.v_buf.ptr())?;
        let gate_host = if g.output_gate {
            let mut buf = vec![0u8; n_toks * q_w * 2];
            self.rt.copy_dtoh(&mut buf, self.gate_buf.ptr())?;
            Some(buf)
        } else {
            None
        };
        let qn = self.host_qk_norms[local_l].q_norm.as_deref();
        let kn = self.host_qk_norms[local_l].k_norm.as_deref();
        let mut out_host = vec![0u8; n_toks * q_w * 2];

        let MixerSpec::GqaAttn { pos_enc, .. } = &self.spec.layers[global_l].mixer else {
            unreachable!("validated GqaAttn");
        };

        let run_one = |rt: &RocmRuntime,
                       kv_cache: &RocmLayerKv,
                       tok_idx: usize,
                       slot: usize,
                       pos: usize,
                       global_base: usize,
                       global_limit: usize,
                       q_row: &mut [u8],
                       k_row: &mut [u8],
                       v_row: &[u8],
                       gate_row: Option<&[u8]>,
                       out_row: &mut [u8]|
         -> Result<()> {
            let _ = tok_idx;
            match kv_cache {
                RocmLayerKv::SwaBf16(slots) => {
                    let (bk, bv) = &slots[slot];
                    let kv_cap = g.window + siphon::SWA_RING_EXTRA;
                    let mut kh = vec![0u8; bk.byte_len()];
                    let mut vh = vec![0u8; bv.byte_len()];
                    rt.copy_dtoh(&mut kh, bk.ptr())?;
                    rt.copy_dtoh(&mut vh, bv.ptr())?;
                    apply_rope_and_kv_append_host(
                        q_row, k_row, v_row, &mut kh, &mut vh, pos, 1, g.n_q, g.n_kv, g.head_dim,
                        g.qk_norm, qn, kn, pos_enc, kv_cap, true,
                    );
                    rt.copy_htod(bk.ptr(), &kh)?;
                    rt.copy_htod(bv.ptr(), &vh)?;
                    run_gqa_attn_host(
                        q_row, &kh, &vh, gate_row, out_row, pos, 1, g.n_q, g.n_kv, g.head_dim,
                        g.scale, g.window, kv_cap, true,
                    );
                }
                RocmLayerKv::GlobalBf16 { k, v } => {
                    let byte_off = global_base * kv_w * 2;
                    let slot_bytes = global_limit * kv_w * 2;
                    let mut kh = vec![0u8; slot_bytes];
                    let mut vh = vec![0u8; slot_bytes];
                    rt.copy_dtoh(&mut kh, k.ptr_at(byte_off))?;
                    rt.copy_dtoh(&mut vh, v.ptr_at(byte_off))?;
                    apply_rope_and_kv_append_host(
                        q_row,
                        k_row,
                        v_row,
                        &mut kh,
                        &mut vh,
                        pos,
                        1,
                        g.n_q,
                        g.n_kv,
                        g.head_dim,
                        g.qk_norm,
                        qn,
                        kn,
                        pos_enc,
                        global_limit,
                        false,
                    );
                    rt.copy_htod(k.ptr_at(byte_off), &kh)?;
                    rt.copy_htod(v.ptr_at(byte_off), &vh)?;
                    run_gqa_attn_host(
                        q_row,
                        &kh,
                        &vh,
                        gate_row,
                        out_row,
                        pos,
                        1,
                        g.n_q,
                        g.n_kv,
                        g.head_dim,
                        g.scale,
                        g.window,
                        global_limit,
                        false,
                    );
                }
                _ => bail!("host fallback does not support this ROCm KV layout"),
            }
            Ok(())
        };

        match kv_mode {
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => {
                for t in 0..n_toks {
                    run_one(
                        &self.rt,
                        &self.kv_caches[local_l],
                        t,
                        slot,
                        pos0 + t,
                        global_base,
                        global_limit,
                        &mut q_host[t * q_w * 2..(t + 1) * q_w * 2],
                        &mut k_host[t * kv_w * 2..(t + 1) * kv_w * 2],
                        &v_host[t * kv_w * 2..(t + 1) * kv_w * 2],
                        gate_host
                            .as_ref()
                            .map(|gb| &gb[t * q_w * 2..(t + 1) * q_w * 2]),
                        &mut out_host[t * q_w * 2..(t + 1) * q_w * 2],
                    )?;
                }
            }
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => {
                for t in 0..n_toks {
                    run_one(
                        &self.rt,
                        &self.kv_caches[local_l],
                        t,
                        slots[t],
                        positions[t],
                        global_bases[t],
                        global_limits[t],
                        &mut q_host[t * q_w * 2..(t + 1) * q_w * 2],
                        &mut k_host[t * kv_w * 2..(t + 1) * kv_w * 2],
                        &v_host[t * kv_w * 2..(t + 1) * kv_w * 2],
                        gate_host
                            .as_ref()
                            .map(|gb| &gb[t * q_w * 2..(t + 1) * q_w * 2]),
                        &mut out_host[t * q_w * 2..(t + 1) * q_w * 2],
                    )?;
                }
            }
        }
        self.rt.copy_htod(self.attn_out.ptr(), &out_host)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "BF16 GQA kernel ABI arguments across QK-norm + Split-K + direct attention"
    )]
    fn launch_bf16_single_attn(
        &self,
        g: AttnGeom,
        kv_k: HipDevicePtr,
        kv_v: HipDevicePtr,
        pos0: usize,
        n_toks: usize,
        kv_cap: usize,
        is_ring: u32,
    ) -> Result<()> {
        let qk_fn = self
            .kernels
            .qk_norm_rope_kv_bf16
            .context("missing laminar_qk_norm_rope_kv_append_bf16")?;
        let eps = g.weightless_eps(self.spec.final_norm.eps);
        let mut qa = HipArgs::default();
        qa.ptr(self.q_buf.ptr())
            .ptr(self.k_buf.ptr())
            .ptr(self.v_buf.ptr())
            .ptr(kv_k)
            .ptr(kv_v)
            .u32(pos0 as u32)
            .u32(n_toks as u32)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(eps)
            .f32(g.rope_theta)
            .u32(g.use_rope)
            .u32(kv_cap as u32)
            .u32(is_ring);
        // SAFETY: Matches `laminar_qk_norm_rope_kv_append_bf16` (BlockIr block=64).
        unsafe {
            qa.launch(
                &self.rt,
                qk_fn,
                [(g.n_q + g.n_kv) as u32, n_toks as u32, 1],
                [64, 1, 1],
            )?;
        }

        let n_splits = if n_toks == 1 {
            bucketed_rocm_attn_splits(pos0)
        } else {
            1
        };
        if n_splits > 1
            && let (Some(sk_fn), Some(red_fn)) = (
                self.kernels.gqa_attn_bf16_splitk,
                self.kernels.gqa_attn_splitk_reduce,
            )
        {
            let mut sa = HipArgs::default();
            sa.ptr(self.q_buf.ptr())
                .ptr(kv_k)
                .ptr(kv_v)
                .ptr(self.attn_part_o.ptr())
                .ptr(self.attn_part_ml.ptr())
                .u32(pos0 as u32)
                .u32(n_toks as u32)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(g.window as u32)
                .u32(kv_cap as u32)
                .u32(is_ring)
                .u32(n_splits);
            // SAFETY: Matches `laminar_gqa_attn_bf16_splitk`.
            unsafe {
                sa.launch(
                    &self.rt,
                    sk_fn,
                    [g.n_q as u32, n_toks as u32, n_splits],
                    [128, 1, 1],
                )?;
            }
            let mut ra = HipArgs::default();
            ra.ptr(self.attn_part_o.ptr())
                .ptr(self.attn_part_ml.ptr())
                .ptr(self.gate_buf.ptr())
                .ptr(self.attn_out.ptr())
                .u32(n_toks as u32)
                .u32(g.n_q as u32)
                .u32(g.head_dim as u32)
                .u32(n_splits)
                .u32(u32::from(g.output_gate));
            // SAFETY: Matches `laminar_gqa_attn_splitk_reduce`.
            unsafe {
                ra.launch(
                    &self.rt,
                    red_fn,
                    [g.n_q as u32, n_toks as u32, 1],
                    [128, 1, 1],
                )?;
            }
            return Ok(());
        }

        let attn_fn = self
            .kernels
            .gqa_attn_bf16
            .context("missing laminar_gqa_attn_bf16")?;
        let mut aa = HipArgs::default();
        aa.ptr(self.q_buf.ptr())
            .ptr(kv_k)
            .ptr(kv_v)
            .ptr(self.gate_buf.ptr())
            .ptr(self.attn_out.ptr())
            .u32(pos0 as u32)
            .u32(n_toks as u32)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(g.scale)
            .u32(g.window as u32)
            .u32(kv_cap as u32)
            .u32(is_ring)
            .u32(u32::from(g.output_gate));
        // SAFETY: Matches `laminar_gqa_attn_bf16`.
        unsafe {
            aa.launch(
                &self.rt,
                attn_fn,
                [g.n_q as u32, n_toks as u32, 1],
                [128, 1, 1],
            )
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "captures graph-compatible M=1 indirect attention for SWA BF16, Global BF16, and Global NVFP4"
    )]
    fn launch_layer_gqa_attention_graph(
        &self,
        local_l: usize,
        g: AttnGeom,
        key: RocmDecodeGraphKey,
    ) -> Result<()> {
        let kv_w = g.n_kv * g.head_dim;
        let eps = g.weightless_eps(self.spec.final_norm.eps);
        match &self.kv_caches[local_l] {
            RocmLayerKv::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let qk_fn = self
                    .kernels
                    .qk_norm_kv_nvfp4_batched
                    .context("missing laminar_qk_norm_kv_append_nvfp4_batched")?;
                let sk_fn = self
                    .kernels
                    .gqa_attn_nvfp4_splitk_batched
                    .context("missing laminar_gqa_attn_nvfp4_splitk_batched")?;
                let red_fn = self
                    .kernels
                    .gqa_attn_splitk_reduce
                    .context("missing laminar_gqa_attn_splitk_reduce")?;
                let mut qa = HipArgs::default();
                qa.ptr(self.q_buf.ptr())
                    .ptr(self.k_buf.ptr())
                    .ptr(self.v_buf.ptr())
                    .ptr(k_u8.ptr())
                    .ptr(k_sc.ptr())
                    .ptr(v_u8.ptr())
                    .ptr(v_sc.ptr())
                    .ptr(self.batch_pos_ids.ptr())
                    .ptr(self.batch_slot_offsets.ptr())
                    .u32(1)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(eps);
                // SAFETY: Matches `laminar_qk_norm_kv_append_nvfp4_batched`.
                unsafe {
                    qa.launch(
                        &self.rt,
                        qk_fn,
                        [(g.n_q + g.n_kv) as u32, 1, 1],
                        [128, 1, 1],
                    )?;
                }
                let mut sa = HipArgs::default();
                sa.ptr(self.q_buf.ptr())
                    .ptr(k_u8.ptr())
                    .ptr(k_sc.ptr())
                    .ptr(v_u8.ptr())
                    .ptr(v_sc.ptr())
                    .ptr(self.attn_part_o.ptr())
                    .ptr(self.attn_part_ml.ptr())
                    .ptr(self.batch_pos_ids.ptr())
                    .ptr(self.batch_slot_offsets.ptr())
                    .u32(1)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(g.scale)
                    .u32(key.n_splits_global);
                // SAFETY: Matches `laminar_gqa_attn_nvfp4_splitk_batched`.
                unsafe {
                    sa.launch(
                        &self.rt,
                        sk_fn,
                        [g.n_q as u32, 1, key.n_splits_global],
                        [128, 1, 1],
                    )?;
                }
                let mut ra = HipArgs::default();
                ra.ptr(self.attn_part_o.ptr())
                    .ptr(self.attn_part_ml.ptr())
                    .ptr(self.gate_buf.ptr())
                    .ptr(self.attn_out.ptr())
                    .u32(1)
                    .u32(g.n_q as u32)
                    .u32(g.head_dim as u32)
                    .u32(key.n_splits_global)
                    .u32(u32::from(g.output_gate));
                // SAFETY: Matches `laminar_gqa_attn_splitk_reduce`.
                unsafe { ra.launch(&self.rt, red_fn, [g.n_q as u32, 1, 1], [128, 1, 1]) }
            }
            RocmLayerKv::SwaBf16(slots) => {
                let (kv_k, kv_v) = &slots[key.slot];
                let kv_cap = g.window + siphon::SWA_RING_EXTRA;
                self.launch_bf16_batched_graph_attn(
                    g,
                    kv_k.ptr(),
                    kv_v.ptr(),
                    kv_cap,
                    1,
                    key.n_splits_global,
                )
            }
            RocmLayerKv::GlobalBf16 { k, v } => {
                let byte_off = key.global_base * kv_w * 2;
                self.launch_bf16_batched_graph_attn(
                    g,
                    k.ptr_at(byte_off),
                    v.ptr_at(byte_off),
                    key.global_limit,
                    0,
                    key.n_splits_global,
                )
            }
            RocmLayerKv::None => unreachable!("GQA layer must have KV cache"),
        }
    }

    fn launch_bf16_batched_graph_attn(
        &self,
        g: AttnGeom,
        kv_k: HipDevicePtr,
        kv_v: HipDevicePtr,
        kv_cap: usize,
        is_ring: u32,
        n_splits: u32,
    ) -> Result<()> {
        let qk_fn = self
            .kernels
            .qk_norm_rope_kv_bf16_batched
            .context("missing laminar_qk_norm_rope_kv_append_bf16_batched")?;
        let eps = g.weightless_eps(self.spec.final_norm.eps);
        let mut qa = HipArgs::default();
        qa.ptr(self.q_buf.ptr())
            .ptr(self.k_buf.ptr())
            .ptr(self.v_buf.ptr())
            .ptr(kv_k)
            .ptr(kv_v)
            .ptr(self.batch_pos_ids.ptr())
            .u32(1)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(eps)
            .f32(g.rope_theta)
            .u32(g.use_rope)
            .u32(kv_cap as u32)
            .u32(is_ring)
            .u32(0);
        // SAFETY: Matches `laminar_qk_norm_rope_kv_append_bf16_batched` (BlockIr block=64).
        unsafe {
            qa.launch(&self.rt, qk_fn, [(g.n_q + g.n_kv) as u32, 1, 1], [64, 1, 1])?;
        }
        if n_splits > 1
            && let (Some(sk_fn), Some(red_fn)) = (
                self.kernels.gqa_attn_bf16_batched_splitk,
                self.kernels.gqa_attn_splitk_reduce,
            )
        {
            let mut sa = HipArgs::default();
            sa.ptr(self.q_buf.ptr())
                .ptr(kv_k)
                .ptr(kv_v)
                .ptr(self.attn_part_o.ptr())
                .ptr(self.attn_part_ml.ptr())
                .ptr(self.batch_pos_ids.ptr())
                .u32(1)
                .u32(g.n_q as u32)
                .u32(g.n_kv as u32)
                .u32(g.head_dim as u32)
                .f32(g.scale)
                .u32(g.window as u32)
                .u32(kv_cap as u32)
                .u32(is_ring)
                .u32(n_splits)
                .u32(0);
            // SAFETY: Matches `laminar_gqa_attn_bf16_batched_splitk`.
            unsafe {
                sa.launch(&self.rt, sk_fn, [g.n_q as u32, 1, n_splits], [128, 1, 1])?;
            }
            let mut ra = HipArgs::default();
            ra.ptr(self.attn_part_o.ptr())
                .ptr(self.attn_part_ml.ptr())
                .ptr(self.gate_buf.ptr())
                .ptr(self.attn_out.ptr())
                .u32(1)
                .u32(g.n_q as u32)
                .u32(g.head_dim as u32)
                .u32(n_splits)
                .u32(u32::from(g.output_gate));
            // SAFETY: Matches `laminar_gqa_attn_splitk_reduce`.
            return unsafe { ra.launch(&self.rt, red_fn, [g.n_q as u32, 1, 1], [128, 1, 1]) };
        }
        let attn_fn = self
            .kernels
            .gqa_attn_bf16_batched
            .context("missing laminar_gqa_attn_bf16_batched")?;
        let mut aa = HipArgs::default();
        aa.ptr(self.q_buf.ptr())
            .ptr(kv_k)
            .ptr(kv_v)
            .ptr(self.gate_buf.ptr())
            .ptr(self.attn_out.ptr())
            .ptr(self.batch_pos_ids.ptr())
            .u32(1)
            .u32(g.n_q as u32)
            .u32(g.n_kv as u32)
            .u32(g.head_dim as u32)
            .f32(g.scale)
            .u32(g.window as u32)
            .u32(kv_cap as u32)
            .u32(is_ring)
            .u32(u32::from(g.output_gate))
            .u32(0);
        // SAFETY: Matches `laminar_gqa_attn_bf16_batched`.
        unsafe { aa.launch(&self.rt, attn_fn, [g.n_q as u32, 1, 1], [128, 1, 1]) }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records full M=1 transformer forward pass + NVFP4 LM-head + argmax into a single HIP Graph"
    )]
    fn launch_m1_graph_body(&self, key: RocmDecodeGraphKey) -> Result<()> {
        let h = self.spec.hidden;
        let mut pre_normed_ready = false;
        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            let lspec = &self.spec.layers[global_l];

            if !matches!(lspec.mixer, MixerSpec::None) {
                let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                if !pre_normed_ready {
                    let in_w = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("mixer layer missing input_norm")?;
                    self.launch_rmsnorm(
                        self.residual.ptr(),
                        in_w.ptr(),
                        self.normed.ptr(),
                        pre_mixer.eps,
                        h,
                        1,
                        norm_plus_one_flag(pre_mixer.kind),
                    )?;
                }
                let g = AttnGeom::from_mixer(&lspec.mixer);
                let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                    bail!("RocmDecoderBackend graph expects GqaAttn mixer");
                };
                self.launch_qkv_projections(attn, g, 1)?;
                self.launch_layer_gqa_attention_graph(local_l, g, key)?;
                self.launch_linear(
                    self.attn_out.ptr(),
                    &attn.o_proj,
                    self.sub_out.ptr(),
                    1,
                    h,
                    g.n_q * g.head_dim,
                )?;
                self.run_post_attn_and_pre_ffn_norm(local_l, 1)?;
            }

            if let Some(ffn_spec) = lspec.ffn.as_ref() {
                if matches!(lspec.mixer, MixerSpec::None) && !pre_normed_ready {
                    let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                    let w = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].input_norm.as_ref())
                        .context("FFN-only layer missing norm weight")?;
                    self.launch_rmsnorm(
                        self.residual.ptr(),
                        w.ptr(),
                        self.normed.ptr(),
                        pre_ffn.eps,
                        h,
                        1,
                        norm_plus_one_flag(pre_ffn.kind),
                    )?;
                }
                match (ffn_spec, self.layers[local_l].ffn.as_ref()) {
                    (
                        FfnSpec::DenseSwiGlu { intermediate_size },
                        Some(GenericFfnWeights::Dense(dw)),
                    ) => self.run_dense_ffn(dw, *intermediate_size, false, 1)?,
                    (
                        FfnSpec::DenseRelu2 {
                            intermediate_size,
                            tanh_clamp,
                        },
                        Some(GenericFfnWeights::Dense(dw)),
                    ) => {
                        ensure!(tanh_clamp.is_none(), "DenseRelu2 expects unclamped ReLU²");
                        self.run_dense_ffn(dw, *intermediate_size, true, 1)?;
                    }
                    (
                        FfnSpec::Moe {
                            num_experts,
                            top_k,
                            expert_intermediate_size,
                            shared_experts,
                            shared_intermediate_size,
                            router,
                            route_scale,
                            norm_topk_prob,
                            activation,
                            ..
                        },
                        Some(GenericFfnWeights::Moe(mw)),
                    ) => self.run_moe_ffn(
                        mw,
                        *num_experts,
                        *top_k,
                        *expert_intermediate_size,
                        (*shared_experts > 0).then_some(*shared_intermediate_size),
                        *router,
                        *route_scale,
                        *norm_topk_prob,
                        *activation,
                        1,
                    )?,
                    _ => bail!("RocmDecoderBackend graph unsupported FFN spec/weight combination"),
                }
                pre_normed_ready = self.run_post_ffn_and_next_norm(local_l, 1)?;
            } else {
                pre_normed_ready = false;
            }
        }

        if key.compute_logits && self.stage.has_lm_head {
            let vocab = self.spec.vocab;
            let final_norm = self
                .final_norm
                .as_ref()
                .context("ROCm tail stage missing final_norm")?;
            self.launch_rmsnorm(
                self.residual.ptr(),
                final_norm.ptr(),
                self.normed.ptr(),
                self.spec.final_norm.eps,
                h,
                1,
                norm_plus_one_flag(self.spec.final_norm.kind),
            )?;
            let Some(LinearWeight::Nvfp4(lm)) = self.lm_head.as_ref() else {
                bail!("HIP Graph decode path requires NVFP4 lm_head");
            };
            let nv = self
                .kernels
                .nvfp4
                .as_ref()
                .context("NVFP4 lm_head requires NVFP4 ROCm kernels")?;
            let mut a = HipArgs::default();
            a.ptr(self.normed.ptr())
                .ptr(lm.w_u8.ptr())
                .ptr(lm.sc_u8.ptr())
                .ptr(self.logits_f32.ptr())
                .f32(lm.gs2)
                .f32(self.spec.lm_head.output_multiplier)
                .f32(self.spec.lm_head.logit_softcap.unwrap_or(0.0))
                .u32(1)
                .u32(vocab as u32)
                .u32(h as u32);
            // SAFETY: Matches `laminar_lm_head_nvfp4_f32`.
            unsafe {
                a.launch(
                    &self.rt,
                    nv.lm_head_nvfp4,
                    [(vocab as u32).div_ceil(4), 1, 1],
                    [128, 1, 1],
                )?;
            }
            if key.run_argmax {
                let mut am = HipArgs::default();
                am.ptr(self.logits_f32.ptr())
                    .ptr(self.argmax_ids.ptr())
                    .u32(1)
                    .u32(vocab as u32);
                // SAFETY: Matches `laminar_argmax_f32`.
                unsafe {
                    am.launch(&self.rt, self.kernels.argmax_f32, [1, 1, 1], [256, 1, 1])?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches dense SwiGLU/ReLU2 across M=1 GEMV, W4A8/W4A16 prefill, small-M WMMA, and BF16 fallback"
    )]
    fn run_dense_ffn(
        &self,
        ffn: &GenericDenseFfnWeights<RocmBuffer>,
        inter: usize,
        is_relu2: bool,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        if is_relu2 {
            self.launch_linear(
                self.normed.ptr(),
                &ffn.up,
                self.mlp_act.ptr(),
                n_toks,
                inter,
                h,
            )?;
            let n_elems = (n_toks * inter) as u32;
            let mut a = HipArgs::default();
            a.ptr(self.mlp_act.ptr())
                .ptr(self.mlp_act.ptr())
                .u32(n_elems);
            // SAFETY: Matches `laminar_relu2_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    self.kernels.relu2_bf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                )?;
            }
        } else if let (Some(LinearWeight::Nvfp4(wg)), LinearWeight::Nvfp4(wu), Some(nv)) =
            (ffn.gate.as_ref(), &ffn.up, self.kernels.nvfp4.as_ref())
        {
            if n_toks == 1 {
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(wu.w_u8.ptr())
                    .ptr(wu.sc_u8.ptr())
                    .ptr(self.mlp_act.ptr())
                    .f32(wg.gs2)
                    .f32(wu.gs2)
                    .u32(inter as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
                unsafe {
                    a.launch(
                        &self.rt,
                        nv.gemv_nvfp4_gate_up_swiglu,
                        [(inter as u32).div_ceil(4), 1, 1],
                        [128, 1, 1],
                    )?;
                }
            } else if n_toks >= 64
                && self.use_w4a8_prefill
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                self.launch_quant_act_fp8(self.normed.ptr(), n_toks, h)?;
                let mut a = HipArgs::default();
                a.ptr(self.act_fp8.ptr())
                    .ptr(self.act_fp8_scale.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(wu.w_u8.ptr())
                    .ptr(wu.sc_u8.ptr())
                    .ptr(self.mlp_act.ptr())
                    .f32(wg.gs2)
                    .f32(wu.gs2)
                    .u32(n_toks as u32)
                    .u32(inter as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16` (128x64 tile).
                unsafe {
                    a.launch(
                        &self.rt,
                        w4a8.gemm_nvfp4_w4a8_prefill_gate_up_swiglu,
                        [
                            (inter as u32).div_ceil(64),
                            (n_toks as u32).div_ceil(128),
                            1,
                        ],
                        [256, 1, 1],
                    )?;
                }
            } else if n_toks >= 64 {
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(wu.w_u8.ptr())
                    .ptr(wu.sc_u8.ptr())
                    .ptr(self.mlp_act.ptr())
                    .f32(wg.gs2)
                    .f32(wu.gs2)
                    .u32(n_toks as u32)
                    .u32(inter as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16` (128x64 tile).
                unsafe {
                    a.launch(
                        &self.rt,
                        nv.gemm_nvfp4_prefill_gate_up_swiglu,
                        [
                            (inter as u32).div_ceil(64),
                            (n_toks as u32).div_ceil(128),
                            1,
                        ],
                        [256, 1, 1],
                    )?;
                }
            } else {
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(wg.w_u8.ptr())
                    .ptr(wg.sc_u8.ptr())
                    .ptr(wu.w_u8.ptr())
                    .ptr(wu.sc_u8.ptr())
                    .ptr(self.mlp_act.ptr())
                    .f32(wg.gs2)
                    .f32(wu.gs2)
                    .u32(n_toks as u32)
                    .u32(inter as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16` (64x64 tile).
                unsafe {
                    a.launch(
                        &self.rt,
                        nv.gemm_nvfp4_gate_up_swiglu,
                        [(inter as u32).div_ceil(64), (n_toks as u32).div_ceil(64), 1],
                        [128, 1, 1],
                    )?;
                }
            }
        } else {
            let gate_w = ffn
                .gate
                .as_ref()
                .context("DenseSwiGlu requires gate_proj")?;
            self.launch_linear(
                self.normed.ptr(),
                gate_w,
                self.mlp_gate_buf.ptr(),
                n_toks,
                inter,
                h,
            )?;
            self.launch_linear(
                self.normed.ptr(),
                &ffn.up,
                self.mlp_up_buf.ptr(),
                n_toks,
                inter,
                h,
            )?;
            let n_elems = (n_toks * inter) as u32;
            let mut a = HipArgs::default();
            a.ptr(self.mlp_gate_buf.ptr())
                .ptr(self.mlp_up_buf.ptr())
                .ptr(self.mlp_act.ptr())
                .u32(n_elems);
            // SAFETY: Matches `laminar_swiglu_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    self.kernels.swiglu_bf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                )?;
            }
        }
        self.launch_linear(
            self.mlp_act.ptr(),
            &ffn.down,
            self.sub_out.ptr(),
            n_toks,
            h,
            inter,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "MoE router, top-k, routed experts, and shared expert dispatch"
    )]
    fn run_moe_ffn(
        &self,
        mw: &GenericMoeWeights<RocmBuffer>,
        num_experts: usize,
        top_k: usize,
        moe_inter: usize,
        shared_inter: Option<usize>,
        router: RouterKind,
        route_scale: f32,
        norm_topk_prob: bool,
        activation: MoeActivation,
        n_toks: usize,
    ) -> Result<()> {
        let h = self.spec.hidden;
        // 1. Router logits -> F32
        match &mw.router_w {
            LinearWeight::Bf16 { w: rw, .. } => {
                let rfn = self
                    .kernels
                    .router_gemm_bf16_f32
                    .context("missing laminar_moe_router_gemm_bf16_f32")?;
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(rw.ptr())
                    .ptr(self.moe_router_logits.ptr())
                    .u32(n_toks as u32)
                    .u32(num_experts as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_moe_router_gemm_bf16_f32`.
                unsafe {
                    a.launch(
                        &self.rt,
                        rfn,
                        [
                            (num_experts as u32).div_ceil(64),
                            (n_toks as u32).div_ceil(64),
                            1,
                        ],
                        [128, 1, 1],
                    )?;
                }
            }
            _ => bail!("RocmDecoderBackend MoE router currently expects BF16 router weight"),
        }

        // 2. Top-K routing
        match router {
            RouterKind::SigmoidBias { n_group, .. } if n_group <= 1 => {
                let rfn = self
                    .kernels
                    .moe_router_sigmoid_bias
                    .context("missing laminar_moe_router_sigmoid_bias_topk")?;
                let mut a = HipArgs::default();
                a.ptr(self.moe_router_logits.ptr())
                    .ptr(mw.router_bias.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(self.moe_topk_weights.ptr())
                    .u32(n_toks as u32)
                    .u32(num_experts as u32)
                    .u32(top_k as u32)
                    .u32(u32::from(norm_topk_prob))
                    .f32(route_scale);
                // SAFETY: Matches `laminar_moe_router_sigmoid_bias_topk`.
                unsafe {
                    a.launch(&self.rt, rfn, [n_toks as u32, 1, 1], [128, 1, 1])?;
                }
            }
            RouterKind::SigmoidBias {
                n_group,
                topk_group,
            } => {
                self.rt.sync()?;
                let mut lg_bytes = vec![0u8; n_toks * num_experts * 4];
                self.rt
                    .copy_dtoh(&mut lg_bytes, self.moe_router_logits.ptr())?;
                let mut bias_bytes = vec![0u8; num_experts * 4];
                if mw.router_bias.byte_len() >= num_experts * 4 {
                    self.rt.copy_dtoh(&mut bias_bytes, mw.router_bias.ptr())?;
                }
                let mut id_b = vec![0u8; n_toks * top_k * 4];
                let mut wt_b = vec![0u8; n_toks * top_k * 4];
                sigmoid_bias_grouped_topk_cpu(
                    &lg_bytes,
                    &bias_bytes,
                    &mut id_b,
                    &mut wt_b,
                    n_toks,
                    num_experts,
                    top_k,
                    n_group,
                    topk_group,
                    route_scale,
                    norm_topk_prob,
                );
                self.rt.copy_htod(self.moe_topk_ids.ptr(), &id_b)?;
                self.rt.copy_htod(self.moe_topk_weights.ptr(), &wt_b)?;
            }
            RouterKind::Softmax => {
                let rfn = self
                    .kernels
                    .moe_router_softmax
                    .context("missing laminar_moe_router_softmax_topk")?;
                let mut a = HipArgs::default();
                a.ptr(self.moe_router_logits.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(self.moe_topk_weights.ptr())
                    .i32(i32::try_from(n_toks).unwrap_or(i32::MAX))
                    .i32(i32::try_from(num_experts).unwrap_or(i32::MAX))
                    .i32(i32::try_from(top_k).unwrap_or(i32::MAX))
                    .i32(i32::from(norm_topk_prob));
                // SAFETY: Matches `laminar_moe_router_softmax_topk`.
                unsafe {
                    a.launch(&self.rt, rfn, [n_toks as u32, 1, 1], [128, 1, 1])?;
                }
            }
            other @ RouterKind::SqrtSoftplusBias => {
                bail!("RocmDecoderBackend does not yet support router {other:?}")
            }
        }

        // 3. Routed Expert W1/GateUp + W2 Combine
        let tk_total = (n_toks * top_k) as u32;
        match (&mw.expert_up_slab, &mw.expert_down_slab, activation) {
            (
                StackedExpertWeights::Bf16 { w: w1, .. },
                StackedExpertWeights::Bf16 { w: w2, .. },
                MoeActivation::Relu2,
            ) => {
                let f1 = self
                    .kernels
                    .moe_bf16_w1_relu2
                    .context("missing laminar_moe_bf16_w1_relu2")?;
                let f2 = self
                    .kernels
                    .moe_bf16_down_combine
                    .context("missing laminar_moe_bf16_down_combine")?;
                let mut a1 = HipArgs::default();
                a1.ptr(self.normed.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(w1.ptr())
                    .ptr(self.moe_expert_hidden.ptr())
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(h as u32)
                    .u32(moe_inter as u32);
                // SAFETY: Matches `laminar_moe_bf16_w1_relu2`.
                unsafe {
                    a1.launch(
                        &self.rt,
                        f1,
                        [(moe_inter as u32).div_ceil(4), tk_total, 1],
                        [128, 1, 1],
                    )?;
                }
                let mut a2 = HipArgs::default();
                a2.ptr(self.moe_expert_hidden.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(self.moe_topk_weights.ptr())
                    .ptr(w2.ptr())
                    .ptr(self.sub_out.ptr())
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(h as u32)
                    .u32(moe_inter as u32);
                // SAFETY: Matches `laminar_moe_bf16_down_combine`.
                unsafe {
                    a2.launch(
                        &self.rt,
                        f2,
                        [(h as u32).div_ceil(4), n_toks as u32, 1],
                        [128, 1, 1],
                    )?;
                }
            }
            (
                StackedExpertWeights::Nvfp4 {
                    w_u8: w1q,
                    sc_u8: w1s,
                    gs2: gs1,
                    ..
                },
                StackedExpertWeights::Nvfp4 {
                    w_u8: w2q,
                    sc_u8: w2s,
                    gs2,
                    ..
                },
                MoeActivation::Relu2,
            ) => {
                let f1 = self
                    .kernels
                    .moe_nvfp4_w1_relu2
                    .context("missing laminar_moe_nvfp4_w1_relu2")?;
                let f2 = self
                    .kernels
                    .moe_nvfp4_w2_combine
                    .context("missing laminar_moe_nvfp4_w2_combine")?;
                let mut a1 = HipArgs::default();
                a1.ptr(self.normed.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(w1q.ptr())
                    .ptr(w1s.ptr())
                    .ptr(self.moe_expert_hidden.ptr())
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(h as u32)
                    .u32(moe_inter as u32)
                    .f32(*gs1);
                // SAFETY: Matches `laminar_moe_nvfp4_w1_relu2`.
                unsafe {
                    a1.launch(
                        &self.rt,
                        f1,
                        [(moe_inter as u32).div_ceil(4), tk_total, 1],
                        [128, 1, 1],
                    )?;
                }
                let mut a2 = HipArgs::default();
                a2.ptr(self.moe_expert_hidden.ptr())
                    .ptr(self.moe_topk_ids.ptr())
                    .ptr(self.moe_topk_weights.ptr())
                    .ptr(w2q.ptr())
                    .ptr(w2s.ptr())
                    .ptr(self.sub_out.ptr())
                    .u32(n_toks as u32)
                    .u32(top_k as u32)
                    .u32(h as u32)
                    .u32(moe_inter as u32)
                    .f32(*gs2);
                // SAFETY: Matches `laminar_moe_nvfp4_w2_combine`.
                unsafe {
                    a2.launch(
                        &self.rt,
                        f2,
                        [(h as u32).div_ceil(4), n_toks as u32, 1],
                        [128, 1, 1],
                    )?;
                }
            }
            _ => bail!("RocmDecoderBackend MoE currently supports Bf16/Nvfp4 Relu2 experts"),
        }

        // 4. Optional shared expert
        if let (Some(si), Some(su), Some(sd)) =
            (shared_inter, mw.shared_up.as_ref(), mw.shared_down.as_ref())
        {
            self.launch_linear(self.normed.ptr(), su, self.mlp_act.ptr(), n_toks, si, h)?;
            let n_elems = (n_toks * si) as u32;
            let mut a = HipArgs::default();
            a.ptr(self.mlp_act.ptr())
                .ptr(self.mlp_act.ptr())
                .u32(n_elems);
            // SAFETY: Matches `laminar_relu2_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    self.kernels.relu2_bf16,
                    [n_elems.div_ceil(256), 1, 1],
                    [256, 1, 1],
                )?;
            }
            self.launch_linear(
                self.mlp_act.ptr(),
                sd,
                self.moe_shared_out.ptr(),
                n_toks,
                h,
                si,
            )?;
            self.launch_add_inplace(self.sub_out.ptr(), self.moe_shared_out.ptr(), n_toks * h)?;
        }
        Ok(())
    }

    fn run_post_attn_and_pre_ffn_norm(&self, local_l: usize, n_toks: usize) -> Result<()> {
        let h = self.spec.hidden;
        let global_l = self.stage.start_layer + local_l;
        let lspec = &self.spec.layers[global_l];
        let lw = &self.layers[local_l];
        let has_ffn = lspec.ffn.is_some();
        let pre_ffn_spec = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
        let pre_ffn_w = lw.pre_ffn_norm.as_ref().or(lw.post_attn_norm.as_ref());

        if has_ffn
            && let (Some(post_attn), Some(post_attn_w), Some(pre_ffn_w_buf)) = (
                lspec.post_mixer_norm,
                lw.post_attn_norm.as_ref(),
                lw.pre_ffn_norm.as_ref(),
            )
            && is_plus_one_norm(post_attn.kind)
            && is_plus_one_norm(pre_ffn_spec.kind)
        {
            return self.launch_post_norm_add_rmsnorm(
                self.residual.ptr(),
                self.sub_out.ptr(),
                post_attn_w.ptr(),
                pre_ffn_w_buf.ptr(),
                self.normed.ptr(),
                post_attn.eps,
                pre_ffn_spec.eps,
                h,
                n_toks,
                1,
            );
        }
        if let (Some(post_attn), Some(post_attn_w)) =
            (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
        {
            self.launch_rmsnorm(
                self.sub_out.ptr(),
                post_attn_w.ptr(),
                self.normed.ptr(),
                post_attn.eps,
                h,
                n_toks,
                norm_plus_one_flag(post_attn.kind),
            )?;
            self.launch_add_inplace(self.residual.ptr(), self.normed.ptr(), n_toks * h)?;
        } else {
            self.launch_add_inplace(self.residual.ptr(), self.sub_out.ptr(), n_toks * h)?;
        }
        if has_ffn {
            let pre_ffn_w = pre_ffn_w.context("FFN layer requires pre_ffn_norm")?;
            self.launch_rmsnorm(
                self.residual.ptr(),
                pre_ffn_w.ptr(),
                self.normed.ptr(),
                pre_ffn_spec.eps,
                h,
                n_toks,
                norm_plus_one_flag(pre_ffn_spec.kind),
            )?;
        }
        Ok(())
    }

    fn run_post_ffn_and_next_norm(&self, local_l: usize, n_toks: usize) -> Result<bool> {
        let h = self.spec.hidden;
        let global_l = self.stage.start_layer + local_l;
        let lspec = &self.spec.layers[global_l];
        let lw = &self.layers[local_l];
        let has_next =
            local_l + 1 < self.layers.len() && self.layers[local_l + 1].input_norm.is_some();
        let next_pre = has_next.then(|| {
            self.spec.layers[global_l + 1]
                .pre_mixer_norm
                .unwrap_or(self.spec.final_norm)
        });
        if let (Some(post_ffn), Some(post_ffn_w)) = (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
            && is_plus_one_norm(post_ffn.kind)
            && next_pre.is_none_or(|n| is_plus_one_norm(n.kind))
        {
            let next_w = self
                .layers
                .get(local_l + 1)
                .and_then(|x| x.input_norm.as_ref())
                .map_or(post_ffn_w.ptr(), RocmBuffer::ptr);
            let next_eps = next_pre.map_or(self.spec.final_norm.eps, |n| n.eps);
            self.launch_post_norm_add_rmsnorm(
                self.residual.ptr(),
                self.sub_out.ptr(),
                post_ffn_w.ptr(),
                next_w,
                self.normed.ptr(),
                post_ffn.eps,
                next_eps,
                h,
                n_toks,
                u32::from(has_next),
            )?;
            return Ok(has_next);
        }
        if let (Some(post_ffn), Some(post_ffn_w)) = (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
        {
            self.launch_rmsnorm(
                self.sub_out.ptr(),
                post_ffn_w.ptr(),
                self.normed.ptr(),
                post_ffn.eps,
                h,
                n_toks,
                norm_plus_one_flag(post_ffn.kind),
            )?;
            self.launch_add_inplace(self.residual.ptr(), self.normed.ptr(), n_toks * h)?;
        } else {
            self.launch_add_inplace(self.residual.ptr(), self.sub_out.ptr(), n_toks * h)?;
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs final RMSNorm, NVFP4/BF16 LM-head projection, and argmax"
    )]
    fn run_lm_head_and_argmax(
        &mut self,
        n_toks: usize,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let vocab = self.spec.vocab;
        let (rows, src_off_bytes) = if all_rows_logits {
            (n_toks, 0usize)
        } else {
            (1usize, (n_toks - 1) * h * 2)
        };
        let final_norm = self
            .final_norm
            .as_ref()
            .context("ROCm tail stage missing final_norm")?;
        self.launch_rmsnorm(
            self.residual.ptr_at(src_off_bytes),
            final_norm.ptr(),
            self.normed.ptr(),
            self.spec.final_norm.eps,
            h,
            rows,
            norm_plus_one_flag(self.spec.final_norm.kind),
        )?;

        match self
            .lm_head
            .as_ref()
            .context("ROCm tail stage missing lm_head")?
        {
            LinearWeight::Nvfp4(lm) => {
                let nv = self
                    .kernels
                    .nvfp4
                    .as_ref()
                    .context("NVFP4 lm_head requires NVFP4 ROCm kernels")?;
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(lm.w_u8.ptr())
                    .ptr(lm.sc_u8.ptr())
                    .ptr(self.logits_f32.ptr())
                    .f32(lm.gs2)
                    .f32(self.spec.lm_head.output_multiplier)
                    .f32(self.spec.lm_head.logit_softcap.unwrap_or(0.0))
                    .u32(rows as u32)
                    .u32(vocab as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_lm_head_nvfp4_f32` (4 rows/CTA, grid_y = rows).
                unsafe {
                    a.launch(
                        &self.rt,
                        nv.lm_head_nvfp4,
                        [(vocab as u32).div_ceil(4), rows as u32, 1],
                        [128, 1, 1],
                    )?;
                }
                self.host_logits_f32.clear();
            }
            LinearWeight::Bf16 { w: lm, .. } => {
                let func = self
                    .kernels
                    .gemm_bf16
                    .context("BF16 lm_head requires laminar_gemm_bf16")?;
                let mut a = HipArgs::default();
                a.ptr(self.normed.ptr())
                    .ptr(lm.ptr())
                    .ptr(self.logits_bf16.ptr())
                    .u32(rows as u32)
                    .u32(vocab as u32)
                    .u32(h as u32);
                // SAFETY: Matches `laminar_gemm_bf16`.
                unsafe {
                    a.launch(
                        &self.rt,
                        func,
                        [(vocab as u32).div_ceil(64), (rows as u32).div_ceil(64), 1],
                        [128, 1, 1],
                    )?;
                }
                self.rt.sync()?;
                let mut bf16_bytes = vec![0u8; rows * vocab * 2];
                self.rt.copy_dtoh(&mut bf16_bytes, self.logits_bf16.ptr())?;
                self.host_logits_f32.resize(rows * vocab, 0.0);
                bf16_logits_to_f32_host(
                    &bf16_bytes,
                    rows,
                    vocab,
                    self.spec.lm_head.output_multiplier,
                    self.spec.lm_head.logit_softcap,
                    &mut self.host_logits_f32[..rows * vocab],
                    None,
                );
                let f32_bytes: Vec<u8> = self.host_logits_f32[..rows * vocab]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                self.rt.copy_htod(self.logits_f32.ptr(), &f32_bytes)?;
            }
            _ => bail!("RocmDecoderBackend lm_head supports NVFP4 and BF16 weights"),
        }

        if run_argmax {
            let mut am = HipArgs::default();
            am.ptr(self.logits_f32.ptr())
                .ptr(self.argmax_ids.ptr())
                .u32(rows as u32)
                .u32(vocab as u32);
            // SAFETY: Matches `laminar_argmax_f32`.
            unsafe {
                am.launch(
                    &self.rt,
                    self.kernels.argmax_f32,
                    [rows as u32, 1, 1],
                    [256, 1, 1],
                )?;
            }
        }
        Ok(())
    }
}

impl DecoderBackend for RocmDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "rocm"
    }

    fn device_name(&self) -> String {
        self.rt.device_name().to_owned()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        MAX_GENERIC_ROCM_BATCH
    }

    fn kv_mode(&self) -> DecoderKvMode {
        self.kv_mode
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_hidden_chunk(
            StageInput::Tokens(tokens),
            tokens.len(),
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "full transformer layer loop with fused post-norm + mixer + FFN + LM-head"
    )]
    fn forward_hidden_chunk(
        &mut self,
        input: StageInput<'_>,
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        ensure!(
            n_toks > 0 && n_toks <= self.max_chunk,
            "n_toks {n_toks} out of chunk bounds"
        );
        let h = self.spec.hidden;
        let emb_bytes = n_toks * h * 2;
        match input {
            StageInput::Tokens(tokens) => {
                let embed = self
                    .embed_tokens
                    .as_ref()
                    .context("ROCm stage missing embed_tokens")?;
                embed.gather_rows_to_bf16_bytes(
                    tokens,
                    self.spec.embed.norm,
                    self.spec.embed.scale,
                    &mut self.host_embed_scratch[..emb_bytes],
                )?;
                self.rt
                    .copy_htod_async(self.residual.ptr(), &self.host_embed_scratch[..emb_bytes])?;
            }
            StageInput::HiddenBf16(bytes) => {
                ensure!(bytes.len() == emb_bytes, "hidden BF16 byte size mismatch");
                self.host_embed_scratch[..emb_bytes].copy_from_slice(bytes);
                self.rt
                    .copy_htod_async(self.residual.ptr(), &self.host_embed_scratch[..emb_bytes])?;
            }
        }

        // Fast persistent HIP Graph capture/replay for M=1 decode (1 GPU submission for all layers!).
        if self.can_use_decode_graph
            && n_toks == 1
            && let DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } = kv_mode
        {
            self.host_pos_bytes[..4].copy_from_slice(&(pos0 as u32).to_le_bytes());
            self.host_off_bytes[..4].copy_from_slice(&(global_base as u32).to_le_bytes());
            self.rt
                .copy_htod_async(self.batch_pos_ids.ptr(), &self.host_pos_bytes[..4])?;
            self.rt
                .copy_htod_async(self.batch_slot_offsets.ptr(), &self.host_off_bytes[..4])?;
            self.host_logits_f32.clear();
            let key = RocmDecodeGraphKey {
                slot,
                global_base,
                global_limit,
                n_splits_global: bucketed_rocm_attn_splits(pos0),
                compute_logits,
                run_argmax,
            };
            if let Some(graph) = self.decode_graphs.get(&key) {
                return self.rt.launch_graph(graph);
            }
            let graph = self
                .rt
                .capture_graph(|_rt| self.launch_m1_graph_body(key))?;
            self.rt.launch_graph(&graph)?;
            self.decode_graphs.insert(key, graph);
            return Ok(());
        }

        let mut pre_normed_ready = false;
        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            let lspec = &self.spec.layers[global_l];

            if !matches!(lspec.mixer, MixerSpec::None) {
                let pre_mixer = lspec.pre_mixer_norm.unwrap_or(self.spec.final_norm);
                if !pre_normed_ready {
                    let in_w = self.layers[local_l]
                        .input_norm
                        .as_ref()
                        .context("mixer layer missing input_norm")?;
                    self.launch_rmsnorm(
                        self.residual.ptr(),
                        in_w.ptr(),
                        self.normed.ptr(),
                        pre_mixer.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_mixer.kind),
                    )?;
                }
                let g = AttnGeom::from_mixer(&lspec.mixer);
                {
                    let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                        bail!("RocmDecoderBackend expects GqaAttn mixer");
                    };
                    self.launch_qkv_projections(attn, g, n_toks)?;
                }
                self.run_layer_gqa_attention(local_l, g, n_toks, kv_mode)?;
                {
                    let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                        unreachable!();
                    };
                    self.launch_linear(
                        self.attn_out.ptr(),
                        &attn.o_proj,
                        self.sub_out.ptr(),
                        n_toks,
                        h,
                        g.n_q * g.head_dim,
                    )?;
                }
                self.run_post_attn_and_pre_ffn_norm(local_l, n_toks)?;
            }

            if let Some(ffn_spec) = lspec.ffn.as_ref() {
                if matches!(lspec.mixer, MixerSpec::None) && !pre_normed_ready {
                    let pre_ffn = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                    let w = self.layers[local_l]
                        .pre_ffn_norm
                        .as_ref()
                        .or(self.layers[local_l].input_norm.as_ref())
                        .context("FFN-only layer missing norm weight")?;
                    self.launch_rmsnorm(
                        self.residual.ptr(),
                        w.ptr(),
                        self.normed.ptr(),
                        pre_ffn.eps,
                        h,
                        n_toks,
                        norm_plus_one_flag(pre_ffn.kind),
                    )?;
                }
                match (ffn_spec, self.layers[local_l].ffn.as_ref()) {
                    (
                        FfnSpec::DenseSwiGlu { intermediate_size },
                        Some(GenericFfnWeights::Dense(dw)),
                    ) => {
                        self.run_dense_ffn(dw, *intermediate_size, false, n_toks)?;
                    }
                    (
                        FfnSpec::DenseRelu2 {
                            intermediate_size,
                            tanh_clamp,
                        },
                        Some(GenericFfnWeights::Dense(dw)),
                    ) => {
                        ensure!(
                            tanh_clamp.is_none(),
                            "RocmDecoderBackend DenseRelu2 expects unclamped ReLU²"
                        );
                        self.run_dense_ffn(dw, *intermediate_size, true, n_toks)?;
                    }
                    (
                        FfnSpec::Moe {
                            num_experts,
                            top_k,
                            expert_intermediate_size,
                            shared_experts,
                            shared_intermediate_size,
                            router,
                            route_scale,
                            norm_topk_prob,
                            activation,
                            ..
                        },
                        Some(GenericFfnWeights::Moe(mw)),
                    ) => {
                        self.run_moe_ffn(
                            mw,
                            *num_experts,
                            *top_k,
                            *expert_intermediate_size,
                            (*shared_experts > 0).then_some(*shared_intermediate_size),
                            *router,
                            *route_scale,
                            *norm_topk_prob,
                            *activation,
                            n_toks,
                        )?;
                    }
                    _ => bail!("RocmDecoderBackend unsupported FFN spec/weight combination"),
                }
                pre_normed_ready = self.run_post_ffn_and_next_norm(local_l, n_toks)?;
            } else {
                pre_normed_ready = false;
            }
        }

        if compute_logits && self.stage.has_lm_head {
            self.run_lm_head_and_argmax(n_toks, all_rows_logits, run_argmax)?;
        }
        Ok(())
    }

    fn read_hidden_bf16(&self, n_toks: usize, dst: &mut [u8]) -> Result<()> {
        let bytes = n_toks * self.spec.hidden * 2;
        ensure!(dst.len() >= bytes, "dst buffer too small for hidden BF16");
        self.rt.sync()?;
        self.rt.copy_dtoh(&mut dst[..bytes], self.residual.ptr())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let count = rows * self.spec.vocab;
        if !self.host_logits_f32.is_empty() && self.host_logits_f32.len() >= count {
            return Ok(self.host_logits_f32[..count].to_vec());
        }
        self.rt.sync()?;
        let mut raw = vec![0u8; count * 4];
        self.rt.copy_dtoh(&mut raw, self.logits_f32.ptr())?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        self.rt.sync()?;
        let mut raw = vec![0u8; rows * 4];
        self.rt.copy_dtoh(&mut raw, self.argmax_ids.ptr())?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    fn read_argmax_one(&self) -> Result<u32> {
        self.rt.sync()?;
        let mut raw = [0u8; 4];
        self.rt.copy_dtoh(&mut raw, self.argmax_ids.ptr())?;
        Ok(u32::from_le_bytes(raw))
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        let n_swa = self
            .kv_caches
            .iter()
            .filter(|kv| matches!(kv, RocmLayerKv::SwaBf16(_)))
            .count();
        (n_swa, self.swa_slot_bytes)
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        dst: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        self.rt.sync()?;
        let mut idx = 0usize;
        for kv in &self.kv_caches {
            if let RocmLayerKv::SwaBf16(slots) = kv {
                let (bk, bv) = &slots[slot];
                self.rt
                    .copy_dtoh(&mut dst.swa_k[idx][..bk.byte_len()], bk.ptr())?;
                self.rt
                    .copy_dtoh(&mut dst.swa_v[idx][..bv.byte_len()], bv.ptr())?;
                idx += 1;
            }
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        src: &SwaPrefixSnapshot,
    ) -> Result<()> {
        self.rt.sync()?;
        let mut idx = 0usize;
        for kv in &self.kv_caches {
            if let RocmLayerKv::SwaBf16(slots) = kv {
                let (bk, bv) = &slots[slot];
                self.rt
                    .copy_htod(bk.ptr(), &src.swa_k[idx][..bk.byte_len()])?;
                self.rt
                    .copy_htod(bv.ptr(), &src.swa_v[idx][..bv.byte_len()])?;
                idx += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder_engine::GenericCpuDecoderModel;
    use siphon::BatchModel;

    #[test]
    fn rocm_decoder_matches_cpu_parity_when_amd_gpu_present() {
        if !laminar_runtime::rocm::rocm_is_available() {
            return;
        }
        let prompt = vec![1u32, 7, 13, 5, 2, 9];

        // 1. Synthetic Qwen3 BF16 parity (BF16 WMMA + GQA + RoPE + SwiGLU)
        let dir_bf16 = tempfile::tempdir().expect("tempdir bf16");
        crate::decoder_engine::cpu::tests::write_synthetic_qwen3_bf16_ckpt(dir_bf16.path());
        let mut cpu_bf16 =
            GenericCpuDecoderModel::load(dir_bf16.path(), 64, 2).expect("load CPU synthetic BF16");
        let mut rocm_bf16 = GenericRocmDecoderModel::load(dir_bf16.path(), 64, 2)
            .expect("load ROCm synthetic BF16");
        let cpu_t0 = cpu_bf16
            .prefill_slot(0, &prompt, siphon::SamplingParams::GREEDY)
            .expect("cpu bf16 prefill");
        let rocm_t0 = rocm_bf16
            .prefill_slot(0, &prompt, siphon::SamplingParams::GREEDY)
            .expect("rocm bf16 prefill");
        assert_eq!(
            cpu_t0, rocm_t0,
            "ROCm vs CPU BF16 prefill first-token mismatch"
        );
        let mut tok = cpu_t0;
        for step in 0..4 {
            let ct = cpu_bf16
                .step_batch(&[0], &[tok], &[siphon::SamplingParams::GREEDY])
                .expect("cpu bf16 step")[0];
            let rt = rocm_bf16
                .step_batch(&[0], &[tok], &[siphon::SamplingParams::GREEDY])
                .expect("rocm bf16 step")[0];
            assert_eq!(ct, rt, "ROCm vs CPU BF16 decode mismatch at step {step}");
            tok = ct;
        }

        // 2. Synthetic Muse Glimmer NVFP4 parity (W4A16 GEMV + WMMA + SWA wrap + QKVG + fused post-norm)
        let dir_nv = tempfile::tempdir().expect("tempdir nvfp4");
        crate::decoder_engine::cpu::tests::write_synthetic_muse_glimmer_nvfp4_ckpt(dir_nv.path());
        let mut cpu_nv =
            GenericCpuDecoderModel::load(dir_nv.path(), 64, 2).expect("load CPU synthetic NVFP4");
        let mut rocm_nv =
            GenericRocmDecoderModel::load(dir_nv.path(), 64, 2).expect("load ROCm synthetic NVFP4");
        let cpu_t0 = cpu_nv
            .prefill_slot(0, &prompt, siphon::SamplingParams::GREEDY)
            .expect("cpu nvfp4 prefill");
        let rocm_t0 = rocm_nv
            .prefill_slot(0, &prompt, siphon::SamplingParams::GREEDY)
            .expect("rocm nvfp4 prefill");
        assert_eq!(
            cpu_t0, rocm_t0,
            "ROCm vs CPU NVFP4 prefill first-token mismatch"
        );
        let mut tok = cpu_t0;
        for step in 0..4 {
            let ct = cpu_nv
                .step_batch(&[0], &[tok], &[siphon::SamplingParams::GREEDY])
                .expect("cpu nvfp4 step")[0];
            let rt = rocm_nv
                .step_batch(&[0], &[tok], &[siphon::SamplingParams::GREEDY])
                .expect("rocm nvfp4 step")[0];
            assert_eq!(ct, rt, "ROCm vs CPU NVFP4 decode mismatch at step {step}");
            tok = ct;
        }
    }
}
