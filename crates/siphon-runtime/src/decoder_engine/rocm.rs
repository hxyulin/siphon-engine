//! Thin AMD ROCm / HIP [`DeviceDriver`] adapter for [`LaminarDecoderBackend`].
//!
//! Runs any dense GQA/MHA, Mamba-2, or MoE [`DecoderArchSpec`] checkpoint (`Llama 3`, `Qwen 2/3`,
//! `Gemma 2/3`, `Mistral`, `Muse Glimmer 1.5`, `Nemotron-H`) in `W4A16_NVFP4`, `W4A8_NVFP4`, or
//! `BF16` weights on AMD RDNA 4 (`gfx1201`, RX 9070 XT) via Laminar's canonical HIP C++ kernels
//! and `laminar-runtime::rocm` (`libamdhip64.so` + `libhiprtc.so` dynamic loading, zero
//! compile-time ROCm deps).

use std::{
    collections::{BTreeSet, HashMap},
    ffi::c_void,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::rocm::{CapturedHipGraph, HipDevicePtr, HipFunction, HipModule, RocmRuntime};
use siphon::{MixerSpec, NormKind, QkNormSpec};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, CanonicalWeightPrecision,
    TargetArch, canonical_bundle_spec_for_generic_decoder_with_options,
    emit_canonical_decoder_rocm_source,
};

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderLoadOptions, GenericDecoderEngine,
        MAX_DECODER_LOGIT_ROWS,
    },
    linear_weights::{DeviceBuffer, LinearWeight, Nvfp4Linear},
    weight_loader::DeviceAllocator,
};

use super::{
    common::{
        DecoderDimSummary, bucketed_attn_splits_16, load_and_validate_dense_gqa_spec,
        open_decoder_checkpoint, resolve_prefill_chunk, resolve_stage,
    },
    driver::{
        BufSlice, DecodeGraphKey, DeviceDriver, DriverCaps, GraphMode, KernelArgs, KernelId,
        LinearCtx, ScalarArg,
    },
    unified::{LaminarDecoderBackend, load_stage_checkpoint},
};

/// Maximum concurrent request slots supported by [`RocmDecoderBackend`].
pub const MAX_GENERIC_ROCM_BATCH: usize = MAX_DECODER_LOGIT_ROWS;

/// Maximum Split-K partitions for ROCm decode attention.
const MAX_ROCM_ATTN_SPLITS: u32 = 16;

// ============================================================================
// RAII ROCm Device Buffer & Allocator
// ============================================================================

/// RAII device VRAM (or zero-copy PCIe GTT overflow) allocation owned by a shared [`RocmRuntime`].
pub struct RocmBuffer {
    rt: Arc<RocmRuntime>,
    ptr: HipDevicePtr,
    host_mapped: usize,
    len: usize,
}

static ROCM_GTT_OVERFLOW_BYTES: AtomicUsize = AtomicUsize::new(0);

impl RocmBuffer {
    fn alloc_vram_or_gtt(
        rt: &Arc<RocmRuntime>,
        alloc_bytes: usize,
    ) -> Result<(HipDevicePtr, usize)> {
        // Reserve 128 MiB of free GDDR6 VRAM headroom for amdgpu GPU page tables, HSA queues,
        // HIP Graph instantiation, and display compositor before spilling overflow to GTT.
        const VRAM_RESERVE_BYTES: usize = 128 * 1024 * 1024;
        let allow_gtt = std::env::var("SIPHON_ROCM_NO_GTT").as_deref() != Ok("1");
        let use_vram = !allow_gtt
            || rt.mem_info().map_or(true, |(free, _)| {
                free >= alloc_bytes.saturating_add(VRAM_RESERVE_BYTES)
            });
        if use_vram {
            match rt.alloc(alloc_bytes) {
                Ok(ptr) => return Ok((ptr, 0)),
                Err(vram_err) if !allow_gtt => return Err(vram_err),
                Err(_) => {}
            }
        }
        if std::env::var("SIPHON_ROCM_GTT_MANAGED").as_deref() == Ok("1") {
            let ptr = rt.alloc_managed(alloc_bytes)?;
            ROCM_GTT_OVERFLOW_BYTES.fetch_add(alloc_bytes, Ordering::Relaxed);
            return Ok((ptr, 0));
        }
        let (host_ptr, dev_ptr) = rt
            .alloc_host_mapped(alloc_bytes)
            .context("zero-copy GTT fallback allocation failed")?;
        ROCM_GTT_OVERFLOW_BYTES.fetch_add(alloc_bytes, Ordering::Relaxed);
        Ok((dev_ptr, host_ptr))
    }

    pub(super) fn alloc_zeros(rt: &Arc<RocmRuntime>, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let (ptr, host_mapped) = Self::alloc_vram_or_gtt(rt, alloc_bytes)?;
        if host_mapped != 0 {
            // SAFETY: `host_mapped` is a freshly allocated writable pinned host buffer of `alloc_bytes`.
            unsafe {
                std::ptr::write_bytes(host_mapped as *mut u8, 0, alloc_bytes);
            }
        } else if let Err(e) = rt.memset_zero(ptr, alloc_bytes) {
            // SAFETY: `ptr` was just allocated and is unused.
            unsafe {
                let _ = rt.free(ptr);
            }
            return Err(e);
        }
        Ok(Self {
            rt: Arc::clone(rt),
            ptr,
            host_mapped,
            len: bytes,
        })
    }

    fn upload_bytes(rt: &Arc<RocmRuntime>, bytes: &[u8]) -> Result<Self> {
        let alloc_bytes = bytes.len().max(16);
        let (ptr, host_mapped) = Self::alloc_vram_or_gtt(rt, alloc_bytes)?;
        if !bytes.is_empty() {
            if host_mapped != 0 {
                // SAFETY: `host_mapped` has `alloc_bytes >= bytes.len()` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        host_mapped as *mut u8,
                        bytes.len(),
                    );
                }
            } else if let Err(e) = rt.copy_htod(ptr, bytes) {
                // SAFETY: `ptr` was just allocated and is unused.
                unsafe {
                    let _ = rt.free(ptr);
                }
                return Err(e);
            }
        }
        Ok(Self {
            rt: Arc::clone(rt),
            ptr,
            host_mapped,
            len: bytes.len(),
        })
    }

    #[inline]
    pub(super) const fn ptr(&self) -> HipDevicePtr {
        self.ptr
    }

    #[inline]
    pub(super) const fn ptr_at(&self, byte_offset: usize) -> HipDevicePtr {
        self.ptr + byte_offset as u64
    }
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        if self.host_mapped != 0 {
            // SAFETY: `self.host_mapped` is exclusively owned by this `RocmBuffer` and freed on drop.
            unsafe {
                let _ = self.rt.free_host(self.host_mapped);
            }
            self.host_mapped = 0;
            self.ptr = 0;
        } else if self.ptr != 0 {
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
        shared_mem: u32,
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
        unsafe { rt.launch_raw(func, grid, block, shared_mem, &mut ptrs) }
    }
}

// ============================================================================
// Compiled Canonical ROCm Kernels & JIT Hot-Swap Override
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

struct DflashRocmKernels {
    gemm_bf16_small_n: HipFunction,
    dflash_conv_apply: HipFunction,
    dflash_attn_bf16: HipFunction,
    dflash_topk_vocab: HipFunction,
    sample_topkp_dflash: HipFunction,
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
    dflash_qk_norm_rope_kv: Option<HipFunction>,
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
    mamba2_conv1d_silu: Option<HipFunction>,
    mamba2_ssd_scan: Option<HipFunction>,
    mamba_rmsnorm_gated: Option<HipFunction>,
    ihc_pre_mix_bf16: Option<HipFunction>,
    ihc_post_inject_bf16: Option<HipFunction>,
    compressed_indexer_key_pool_f32: Option<HipFunction>,
    compressed_indexer_group_score_f32: Option<HipFunction>,
    attn_sigmoid_gate_bf16: Option<HipFunction>,
    gemm_fp8_b128_bf16: Option<HipFunction>,
    gemm_int4_g128_bf16: Option<HipFunction>,
    bmm_strided_bf16: Option<HipFunction>,
    moe_int4_g128_gate_up_swiglu_bf16: Option<HipFunction>,
    moe_int4_g128_down_combine_bf16: Option<HipFunction>,
    dfly_mtp_fusion_bf16: Option<HipFunction>,
    dfly_mtp_slot_add_bf16: Option<HipFunction>,
    dfly_build_draft_idx_i32: Option<HipFunction>,
    dfly_lc_add_argmax_conf_bf16: Option<HipFunction>,
    dfly_lc_embed_norm_concat_bf16: Option<HipFunction>,
    dfly_slot_scale_residual_bf16: Option<HipFunction>,
    mla_sparse_kv_share_attn_sink_bf16: Option<HipFunction>,
    mla_kv_rope_prep_bf16: Option<HipFunction>,
    mla_swa_topk_i32: Option<HipFunction>,
    indexer_tok_k_append_f32: Option<HipFunction>,
    compressed_indexer_key_pool_rope_f32: Option<HipFunction>,
    compressed_indexer_q_rope_f32: Option<HipFunction>,
    compressed_indexer_select_topk_i32: Option<HipFunction>,
    compressed_indexer_expand_groups_i32: Option<HipFunction>,
    engram_gated_residual_bf16: Option<HipFunction>,
    ihc_post_inject_pre_mix_bf16: Option<HipFunction>,
    moe_csr_group_u32: Option<HipFunction>,
    moe_int4_g128_gate_up_swiglu_csr_bf16: Option<HipFunction>,
    moe_int4_g128_down_csr_bf16: Option<HipFunction>,
    moe_weighted_combine_bf16: Option<HipFunction>,
    dflash: Option<DflashRocmKernels>,
}

// SAFETY: `HipFunction` handles belong to the loaded module owned by `RocmRuntime` and are safe to
// move across host threads along with `Arc<RocmRuntime>`.
unsafe impl Send for GenericRocmKernels {}
unsafe impl Sync for GenericRocmKernels {}

/// Environment variable pointing to a directory of per-kernel `.hsaco` or `.hip` overrides
/// produced by `laminar jit --arch rocm-gfx1201 --out-dir <dir>` for instant hot-swapping.
pub const ENV_ROCM_JIT_DIR: &str = "SIPHON_ROCM_JIT_DIR";

fn resolve_rocm_jit_override(jit_dir: &Path, symbol: &str) -> Option<(PathBuf, bool)> {
    let hsaco = jit_dir.join(format!("{symbol}.hsaco"));
    if hsaco.is_file() {
        return Some((hsaco, true));
    }
    let hip = jit_dir.join(format!("{symbol}.hip"));
    if hip.is_file() {
        return Some((hip, false));
    }
    None
}

fn load_rocm_kernel_with_jit_override(
    rt: &mut RocmRuntime,
    default_module: HipModule,
    jit_dir: Option<&Path>,
    symbol: &str,
) -> Result<HipFunction> {
    if let Some(dir) = jit_dir
        && let Some((path, is_hsaco)) = resolve_rocm_jit_override(dir, symbol)
    {
        let mod_key = format!("jit_override_{symbol}");
        let ov_mod = if is_hsaco {
            let bytes = std::fs::read(&path)
                .with_context(|| format!("reading ROCm JIT override `{}`", path.display()))?;
            let m = rt
                .load_hsaco(&mod_key, &bytes)
                .with_context(|| format!("loading ROCm JIT .hsaco `{}`", path.display()))?;
            eprintln!(
                "[generic-rocm] JIT hot-swap: loaded `{symbol}` from {}",
                path.display()
            );
            m
        } else {
            let src = std::fs::read_to_string(&path)
                .with_context(|| format!("reading ROCm JIT HIP source `{}`", path.display()))?;
            let (m, _kind) = rt
                .compile_and_load_source(&mod_key, &src, TargetArch::RocmGfx1201, &[])
                .with_context(|| format!("compiling ROCm JIT .hip `{}`", path.display()))?;
            eprintln!(
                "[generic-rocm] JIT hot-swap: compiled `{symbol}` from {}",
                path.display()
            );
            m
        };
        return rt.get_function(ov_mod, symbol).with_context(|| {
            format!(
                "resolving hot-swapped ROCm symbol `{symbol}` in {}",
                path.display()
            )
        });
    }
    rt.get_function(default_module, symbol)
}

impl GenericRocmKernels {
    #[expect(
        clippy::too_many_lines,
        reason = "loads all selected canonical ROCm/HIP kernels for the model bundle"
    )]
    fn compile(rt: &mut RocmRuntime, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let jit_dir = std::env::var_os(ENV_ROCM_JIT_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        if let Some(ref dir) = jit_dir {
            ensure!(
                dir.is_dir(),
                "{ENV_ROCM_JIT_DIR} points to `{}` which is not an existing directory",
                dir.display()
            );
        }
        let src = emit_canonical_decoder_rocm_source(bundle_spec, TargetArch::RocmGfx1201)
            .context("emitting canonical ROCm/HIP decoder bundle from laminar-core")?;
        let (module, _kind) = rt
            .compile_and_load_source("canonical_decoder_rocm", &src, TargetArch::RocmGfx1201, &[])
            .context("compiling and loading canonical ROCm/HIP decoder .hsaco")?;

        let selected: BTreeSet<&'static str> =
            bundle_spec.selected_kernel_names().into_iter().collect();
        let jit_dir_ref = jit_dir.as_deref();
        let req = |rt: &mut RocmRuntime, name: &str| {
            load_rocm_kernel_with_jit_override(rt, module, jit_dir_ref, name)
        };
        let opt = |rt: &mut RocmRuntime, name: &str| -> Result<Option<HipFunction>> {
            if selected.contains(name) {
                Ok(Some(load_rocm_kernel_with_jit_override(
                    rt,
                    module,
                    jit_dir_ref,
                    name,
                )?))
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
                gemv_nvfp4: req(rt, "laminar_gemv_nvfp4_bf16")?,
                gemv_nvfp4_qkvg: req(rt, "laminar_gemv_nvfp4_qkvg_bf16")?,
                gemv_nvfp4_gate_up_swiglu: req(rt, "laminar_gemv_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4: req(rt, "laminar_gemm_nvfp4_bf16")?,
                gemm_nvfp4_qkvg: req(rt, "laminar_gemm_nvfp4_qkvg_bf16")?,
                gemm_nvfp4_gate_up_swiglu: req(rt, "laminar_gemm_nvfp4_gate_up_swiglu_bf16")?,
                gemm_nvfp4_prefill: req(rt, "laminar_gemm_nvfp4_prefill_bf16")?,
                gemm_nvfp4_prefill_qkvg: req(rt, "laminar_gemm_nvfp4_prefill_qkvg_bf16")?,
                gemm_nvfp4_prefill_gate_up_swiglu: req(
                    rt,
                    "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                )?,
                lm_head_nvfp4: req(rt, "laminar_lm_head_nvfp4_f32")?,
            })
        } else {
            None
        };
        let w4a8 = if has_w4a8 {
            Some(W4a8RocmKernels {
                quant_act_fp8_e4m3: req(rt, "laminar_quant_act_fp8_e4m3")?,
                gemm_nvfp4_w4a8_prefill: req(rt, "laminar_gemm_nvfp4_w4a8_prefill_bf16")?,
                gemm_nvfp4_w4a8_prefill_qkvg: req(rt, "laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16")?,
                gemm_nvfp4_w4a8_prefill_gate_up_swiglu: req(
                    rt,
                    "laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16",
                )?,
            })
        } else {
            None
        };
        let dflash = if bundle_spec.include_dflash {
            Some(DflashRocmKernels {
                gemm_bf16_small_n: req(rt, "laminar_gemm_bf16_small_n")?,
                dflash_conv_apply: req(rt, "laminar_dflash_conv_apply")?,
                dflash_attn_bf16: req(rt, "laminar_dflash_attn_bf16")?,
                dflash_topk_vocab: req(rt, "laminar_dflash_topk_vocab")?,
                sample_topkp_dflash: req(rt, "laminar_sample_topkp_dflash_f32")?,
            })
        } else {
            None
        };

        Ok(Self {
            rmsnorm_bf16: req(rt, "laminar_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: req(rt, "laminar_post_norm_add_rmsnorm_bf16")?,
            swiglu_bf16: req(rt, "laminar_swiglu_bf16")?,
            relu2_bf16: req(rt, "laminar_relu2_bf16")?,
            add_inplace_bf16: req(rt, "laminar_add_inplace_bf16")?,
            argmax_f32: req(rt, "laminar_argmax_f32")?,
            gemm_bf16: if has_bf16 {
                Some(req(rt, "laminar_gemm_bf16")?)
            } else {
                None
            },
            nvfp4,
            w4a8,
            qk_norm_rope_kv_bf16: opt(rt, "laminar_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: opt(rt, "laminar_qk_norm_kv_append_nvfp4")?,
            qk_norm_rope_kv_bf16_batched: opt(rt, "laminar_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: opt(rt, "laminar_qk_norm_kv_append_nvfp4_batched")?,
            dflash_qk_norm_rope_kv: opt(rt, "laminar_dflash_qk_norm_rope_kv_append")?,
            gqa_attn_bf16: opt(rt, "laminar_gqa_attn_bf16")?,
            gqa_attn_bf16_splitk: opt(rt, "laminar_gqa_attn_bf16_splitk")?,
            gqa_attn_bf16_batched: opt(rt, "laminar_gqa_attn_bf16_batched")?,
            gqa_attn_bf16_batched_splitk: opt(rt, "laminar_gqa_attn_bf16_batched_splitk")?,
            gqa_attn_nvfp4_splitk: opt(rt, "laminar_gqa_attn_nvfp4_splitk")?,
            gqa_attn_nvfp4_splitk_batched: opt(rt, "laminar_gqa_attn_nvfp4_splitk_batched")?,
            gqa_attn_splitk_reduce: opt(rt, "laminar_gqa_attn_splitk_reduce")?,
            router_gemm_bf16_f32: if has_moe {
                Some(req(rt, "laminar_moe_router_gemm_bf16_f32")?)
            } else {
                None
            },
            moe_router_sigmoid_bias: opt(rt, "laminar_moe_router_sigmoid_bias_topk")?,
            moe_router_softmax: opt(rt, "laminar_moe_router_softmax_topk")?,
            moe_bf16_w1_relu2: opt(rt, "laminar_moe_bf16_w1_relu2")?,
            moe_nvfp4_w1_relu2: opt(rt, "laminar_moe_nvfp4_w1_relu2")?,
            moe_bf16_down_combine: opt(rt, "laminar_moe_bf16_down_combine")?,
            moe_nvfp4_w2_combine: opt(rt, "laminar_moe_nvfp4_w2_combine")?,
            mamba2_conv1d_silu: opt(rt, "laminar_mamba2_conv1d_silu")?,
            mamba2_ssd_scan: opt(rt, "laminar_mamba2_ssd_scan")?,
            mamba_rmsnorm_gated: opt(rt, "laminar_mamba_rmsnorm_gated_bf16")?,
            ihc_pre_mix_bf16: opt(rt, "laminar_ihc_pre_mix_bf16")?,
            ihc_post_inject_bf16: opt(rt, "laminar_ihc_post_inject_bf16")?,
            compressed_indexer_key_pool_f32: opt(rt, "laminar_compressed_indexer_key_pool_f32")?,
            compressed_indexer_group_score_f32: opt(
                rt,
                "laminar_compressed_indexer_group_score_f32",
            )?,
            attn_sigmoid_gate_bf16: opt(rt, "laminar_attn_sigmoid_gate_bf16")?,
            gemm_fp8_b128_bf16: opt(rt, "laminar_gemm_fp8_b128_bf16")?,
            gemm_int4_g128_bf16: opt(rt, "laminar_gemm_int4_g128_bf16")?,
            bmm_strided_bf16: opt(rt, "laminar_bmm_strided_bf16")?,
            moe_int4_g128_gate_up_swiglu_bf16: opt(
                rt,
                "laminar_moe_int4_g128_gate_up_swiglu_bf16",
            )?,
            moe_int4_g128_down_combine_bf16: opt(rt, "laminar_moe_int4_g128_down_combine_bf16")?,
            dfly_mtp_fusion_bf16: opt(rt, "laminar_dfly_mtp_fusion_bf16")?,
            dfly_mtp_slot_add_bf16: opt(rt, "laminar_dfly_mtp_slot_add_bf16")?,
            dfly_build_draft_idx_i32: opt(rt, "laminar_dfly_build_draft_idx_i32")?,
            dfly_lc_add_argmax_conf_bf16: opt(rt, "laminar_dfly_lc_add_argmax_conf_bf16")?,
            dfly_lc_embed_norm_concat_bf16: opt(rt, "laminar_dfly_lc_embed_norm_concat_bf16")?,
            dfly_slot_scale_residual_bf16: opt(rt, "laminar_dfly_slot_scale_residual_bf16")?,
            mla_sparse_kv_share_attn_sink_bf16: opt(
                rt,
                "laminar_mla_sparse_kv_share_attn_sink_bf16",
            )?,
            mla_kv_rope_prep_bf16: opt(rt, "laminar_mla_kv_rope_prep_bf16")?,
            mla_swa_topk_i32: opt(rt, "laminar_mla_swa_topk_i32")?,
            indexer_tok_k_append_f32: opt(rt, "laminar_indexer_tok_k_append_f32")?,
            compressed_indexer_key_pool_rope_f32: opt(
                rt,
                "laminar_compressed_indexer_key_pool_rope_f32",
            )?,
            compressed_indexer_q_rope_f32: opt(rt, "laminar_compressed_indexer_q_rope_f32")?,
            compressed_indexer_select_topk_i32: opt(
                rt,
                "laminar_compressed_indexer_select_topk_i32",
            )?,
            compressed_indexer_expand_groups_i32: opt(
                rt,
                "laminar_compressed_indexer_expand_groups_i32",
            )?,
            engram_gated_residual_bf16: opt(rt, "laminar_engram_gated_residual_bf16")?,
            ihc_post_inject_pre_mix_bf16: opt(rt, "laminar_ihc_post_inject_pre_mix_bf16")?,
            moe_csr_group_u32: opt(rt, "laminar_moe_csr_group_u32")?,
            moe_int4_g128_gate_up_swiglu_csr_bf16: opt(
                rt,
                "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
            )?,
            moe_int4_g128_down_csr_bf16: opt(rt, "laminar_moe_int4_g128_down_csr_bf16")?,
            moe_weighted_combine_bf16: opt(rt, "laminar_moe_weighted_combine_bf16")?,
            dflash,
        })
    }

    const fn resolve(&self, id: KernelId) -> Option<HipFunction> {
        match id {
            KernelId::RmsNormBf16 => Some(self.rmsnorm_bf16),
            KernelId::PostNormAddRmsNormBf16 => Some(self.post_norm_add_rmsnorm),
            KernelId::AddInplaceBf16 => Some(self.add_inplace_bf16),
            KernelId::SwigluBf16 => Some(self.swiglu_bf16),
            KernelId::Relu2Bf16 => Some(self.relu2_bf16),
            KernelId::ArgmaxF32 => Some(self.argmax_f32),
            KernelId::QkNormRopeKvBf16 => self.qk_norm_rope_kv_bf16,
            KernelId::QkNormKvNvfp4 => self.qk_norm_kv_nvfp4,
            KernelId::DflashQkNormRopeKv => self.dflash_qk_norm_rope_kv,
            KernelId::GqaAttnBf16 => self.gqa_attn_bf16,
            KernelId::GqaAttnBf16Splitk => self.gqa_attn_bf16_splitk,
            KernelId::GqaAttnNvfp4Splitk => self.gqa_attn_nvfp4_splitk,
            KernelId::GqaAttnSplitkReduce => self.gqa_attn_splitk_reduce,
            KernelId::QkNormRopeKvBf16Batched => self.qk_norm_rope_kv_bf16_batched,
            KernelId::QkNormKvNvfp4Batched => self.qk_norm_kv_nvfp4_batched,
            KernelId::GqaAttnBf16Batched => self.gqa_attn_bf16_batched,
            KernelId::GqaAttnBf16BatchedSplitk => self.gqa_attn_bf16_batched_splitk,
            KernelId::GqaAttnNvfp4SplitkBatched => self.gqa_attn_nvfp4_splitk_batched,
            KernelId::MoeRouterGemmBf16F32 => self.router_gemm_bf16_f32,
            KernelId::MoeRouterSigmoidBiasTopk => self.moe_router_sigmoid_bias,
            KernelId::MoeRouterSoftmaxTopk => self.moe_router_softmax,
            KernelId::MoeBf16W1Relu2 => self.moe_bf16_w1_relu2,
            KernelId::MoeNvfp4W1Relu2 => self.moe_nvfp4_w1_relu2,
            KernelId::MoeBf16DownCombine => self.moe_bf16_down_combine,
            KernelId::MoeNvfp4W2Combine => self.moe_nvfp4_w2_combine,
            KernelId::Mamba2Conv1dSilu => self.mamba2_conv1d_silu,
            KernelId::Mamba2SsdScan => self.mamba2_ssd_scan,
            KernelId::MambaRmsnormGatedBf16 => self.mamba_rmsnorm_gated,
            KernelId::DflashConvApply => match &self.dflash {
                Some(d) => Some(d.dflash_conv_apply),
                None => None,
            },
            KernelId::DflashAttnBf16 => match &self.dflash {
                Some(d) => Some(d.dflash_attn_bf16),
                None => None,
            },
            KernelId::DflashTopkVocab => match &self.dflash {
                Some(d) => Some(d.dflash_topk_vocab),
                None => None,
            },
            KernelId::SampleTopkpDflashF32 => match &self.dflash {
                Some(d) => Some(d.sample_topkp_dflash),
                None => None,
            },
            KernelId::IhcPreMixBf16 => self.ihc_pre_mix_bf16,
            KernelId::IhcPostInjectBf16 => self.ihc_post_inject_bf16,
            KernelId::CompressedIndexerKeyPoolF32 => self.compressed_indexer_key_pool_f32,
            KernelId::CompressedIndexerGroupScoreF32 => self.compressed_indexer_group_score_f32,
            KernelId::AttnSigmoidGateBf16 => self.attn_sigmoid_gate_bf16,
            KernelId::GemmFp8B128Bf16 => self.gemm_fp8_b128_bf16,
            KernelId::GemmInt4G128Bf16 => self.gemm_int4_g128_bf16,
            KernelId::BmmStridedBf16 => self.bmm_strided_bf16,
            KernelId::MoeInt4G128GateUpSwigluBf16 => self.moe_int4_g128_gate_up_swiglu_bf16,
            KernelId::MoeInt4G128DownCombineBf16 => self.moe_int4_g128_down_combine_bf16,
            KernelId::DflyMtpFusionBf16 => self.dfly_mtp_fusion_bf16,
            KernelId::DflyMtpSlotAddBf16 => self.dfly_mtp_slot_add_bf16,
            KernelId::DflyBuildDraftIdxI32 => self.dfly_build_draft_idx_i32,
            KernelId::DflyLcAddArgmaxConfBf16 => self.dfly_lc_add_argmax_conf_bf16,
            KernelId::DflyLcEmbedNormConcatBf16 => self.dfly_lc_embed_norm_concat_bf16,
            KernelId::DflySlotScaleResidualBf16 => self.dfly_slot_scale_residual_bf16,
            KernelId::MlaSparseKvShareAttnSinkBf16 => self.mla_sparse_kv_share_attn_sink_bf16,
            KernelId::MlaKvRopePrepBf16 => self.mla_kv_rope_prep_bf16,
            KernelId::MlaSwaTopkI32 => self.mla_swa_topk_i32,
            KernelId::IndexerTokKAppendF32 => self.indexer_tok_k_append_f32,
            KernelId::CompressedIndexerKeyPoolRopeF32 => self.compressed_indexer_key_pool_rope_f32,
            KernelId::CompressedIndexerQRopeF32 => self.compressed_indexer_q_rope_f32,
            KernelId::CompressedIndexerSelectTopkI32 => self.compressed_indexer_select_topk_i32,
            KernelId::CompressedIndexerExpandGroupsI32 => self.compressed_indexer_expand_groups_i32,
            KernelId::EngramGatedResidualBf16 => self.engram_gated_residual_bf16,
            KernelId::IhcPostInjectPreMixBf16 => self.ihc_post_inject_pre_mix_bf16,
            KernelId::MoeCsrGroupU32 => self.moe_csr_group_u32,
            KernelId::MoeInt4G128GateUpSwigluCsrBf16 => self.moe_int4_g128_gate_up_swiglu_csr_bf16,
            KernelId::MoeInt4G128DownCsrBf16 => self.moe_int4_g128_down_csr_bf16,
            KernelId::MoeWeightedCombineBf16 => self.moe_weighted_combine_bf16,
            KernelId::EmbedNvfp4Bf16
            | KernelId::MoeRouterGroupTopk
            | KernelId::DflashPackTaps
            | KernelId::DflashSelectorScore
            | KernelId::RopeKvBf16 => None,
        }
    }
}

// ============================================================================
// Thin ROCm DeviceDriver
// ============================================================================

/// Thin AMD ROCm / HIP hardware driver backing [`RocmDecoderBackend`].
pub struct RocmDriver {
    rt: Arc<RocmRuntime>,
    kernels: GenericRocmKernels,
    act_fp8: RocmBuffer,
    act_fp8_scale: RocmBuffer,
    use_w4a8_prefill: bool,
    graph_enabled: bool,
    decode_graphs: HashMap<DecodeGraphKey, CapturedHipGraph>,
}

impl Drop for RocmDriver {
    fn drop(&mut self) {
        let _ = self.rt.sync();
        for (_, graph) in self.decode_graphs.drain() {
            self.rt.destroy_graph(graph);
        }
    }
}

impl RocmDriver {
    fn launch_quant_act_fp8(&self, x: HipDevicePtr, m: usize, k: usize) -> Result<()> {
        let w4a8 = self
            .kernels
            .w4a8
            .as_ref()
            .context("FP8 activation quant requires W4A8 ROCm kernels")?;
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
                0,
            )
        }
    }
}

impl DeviceDriver for RocmDriver {
    type Buf = RocmBuffer;
    type VisionSpan = ();

    fn caps(&self) -> DriverCaps {
        DriverCaps {
            backend_name: "generic-rocm",
            max_batch_limit: MAX_GENERIC_ROCM_BATCH,
            default_prefill_chunk: DEFAULT_DECODER_PREFILL_CHUNK,
            per_slot_kv: true,
            min_storage_offset_align: 0,
            allow_gpu_nvfp4_embed: false,
            allow_nvfp4_kv: true,
            allow_none_global_nope_qk: false,
            max_gpu_attn_head_dim: 512,
            gpu_attn_exact_128: false,
            gpu_weighted_qk_norm: true,
            max_attn_splits: MAX_ROCM_ATTN_SPLITS,
            graph_mode: GraphMode::BatchedDevicePos,
            max_graph_batch: 1,
            dflash_attn_grid_nq: false,
            dflash_attn_block: 128,
            dflash_gpu_selector: false,
            dflash_deferred_pack: false,
            supports_mistral5: false,
            supports_lora: false,
            min_scratch_bytes: 16,
            supports_fused_nvfp4_residual_add: false,
            require_device_zero: false,
        }
    }

    fn device_name(&self) -> String {
        self.rt.device_name().to_owned()
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        RocmBuffer::alloc_zeros(&self.rt, bytes)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        RocmBuffer::upload_bytes(&self.rt, bytes)
    }

    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.rt.copy_htod(dst.ptr_at(dst_offset), src)
    }

    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.copy_dtoh_sync(src, src_offset, dst)
    }

    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.rt.sync()?;
        self.rt.copy_dtoh(dst, src.ptr_at(src_offset))
    }

    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.rt
            .copy_dtod_async(dst.ptr_at(dst_offset), src.ptr_at(src_offset), bytes)
    }

    fn copy_dtod_2d(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        src_pitch: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        dst_pitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.rt.copy_dtod_2d_async(
            dst.ptr_at(dst_offset),
            dst_pitch,
            src.ptr_at(src_offset),
            src_pitch,
            width,
            height,
        )
    }

    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.rt.memset_zero(dst.ptr_at(offset), bytes)
    }

    fn sync(&mut self) -> Result<()> {
        self.rt.sync()
    }

    fn has_kernel(&self, id: KernelId) -> bool {
        self.kernels.resolve(id).is_some()
    }

    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()> {
        let func = self
            .kernels
            .resolve(id)
            .with_context(|| format!("ROCm kernel `{}` not loaded", id.name()))?;
        let mut hip_args = HipArgs::default();
        for s in args.bufs() {
            hip_args.ptr(s.buf.ptr_at(s.offset));
        }
        for &sc in args.scalars() {
            match sc {
                ScalarArg::U32(v) => {
                    hip_args.u32(v);
                }
                ScalarArg::I32(v) => {
                    hip_args.i32(v);
                }
                ScalarArg::F32(v) => {
                    hip_args.f32(v);
                }
            }
        }
        // SAFETY: `KernelArgs` matches canonical Laminar `BlockIr` HIP C++ ABI for `id`.
        unsafe { hip_args.launch(&self.rt, func, grid, block, shared_mem) }
    }

    fn choose_attn_splits(&self, eff_kv: usize, _rows: usize) -> u32 {
        bucketed_attn_splits_16(eff_kv)
    }

    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        match w {
            LinearWeight::Nvfp4(nv) => self.linear_nvfp4(x, nv, y, m, false, ctx),
            LinearWeight::Bf16 {
                w: wb,
                out_dim,
                in_dim,
            } => {
                self.gemm_bf16(x, BufSlice::full(wb), y, m, *out_dim, *in_dim)?;
                Ok(false)
            }
            LinearWeight::Fp8B128 {
                q,
                s,
                out_dim,
                in_dim,
            } => self.linear_fp8_b128(x, q, s, y, m, *out_dim, *in_dim),
            LinearWeight::Int4G128 {
                w_packed,
                scales,
                out_dim,
                in_dim,
            } => self.linear_int4_g128(x, w_packed, scales, y, m, *out_dim, *in_dim),
            other => bail!(
                "RocmDecoderBackend does not yet execute linear weight {:?}",
                other.format()
            ),
        }
    }

    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        _add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        let nv = self
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 linear requires NVFP4 ROCm kernels")?;
        let x_ptr = x.buf.ptr_at(x.offset);
        let y_ptr = y.buf.ptr_at(y.offset);
        if m == 1 {
            let mut args = HipArgs::default();
            args.ptr(x_ptr)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w.gs2)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemv_nvfp4_bf16`.
            unsafe {
                args.launch(
                    &self.rt,
                    nv.gemv_nvfp4,
                    [(w.out_dim as u32).div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                )?;
            }
        } else if m >= 64
            && !ctx.is_dflash
            && self.use_w4a8_prefill
            && let Some(w4a8) = self.kernels.w4a8.as_ref()
        {
            self.launch_quant_act_fp8(x_ptr, m, w.in_dim)?;
            let mut args = HipArgs::default();
            args.ptr(self.act_fp8.ptr())
                .ptr(self.act_fp8_scale.ptr())
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_bf16`.
            unsafe {
                args.launch(
                    &self.rt,
                    w4a8.gemm_nvfp4_w4a8_prefill,
                    [
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ],
                    [256, 1, 1],
                    0,
                )?;
            }
        } else if m >= 64 {
            let mut args = HipArgs::default();
            args.ptr(x_ptr)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_prefill_bf16`.
            unsafe {
                args.launch(
                    &self.rt,
                    nv.gemm_nvfp4_prefill,
                    [
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ],
                    [256, 1, 1],
                    0,
                )?;
            }
        } else {
            let mut args = HipArgs::default();
            args.ptr(x_ptr)
                .ptr(w.w_u8.ptr())
                .ptr(w.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w.gs2)
                .u32(m as u32)
                .u32(w.out_dim as u32)
                .u32(w.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_bf16`.
            unsafe {
                args.launch(
                    &self.rt,
                    nv.gemm_nvfp4,
                    [(w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(16), 1],
                    [128, 1, 1],
                    0,
                )?;
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fused 4-way NVFP4 QKVG across M=1 GEMV, W4A8/W4A16 prefill, and small-M WMMA"
    )]
    fn linear_qkvg(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &LinearWeight<Self::Buf>,
        wk: &LinearWeight<Self::Buf>,
        wv: &LinearWeight<Self::Buf>,
        wg: Option<&LinearWeight<Self::Buf>>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        g_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        if let (
            LinearWeight::Nvfp4(wq_nv),
            LinearWeight::Nvfp4(wk_nv),
            LinearWeight::Nvfp4(wv_nv),
            Some(LinearWeight::Nvfp4(wg_nv)),
            Some(nv),
        ) = (wq, wk, wv, wg, self.kernels.nvfp4.as_ref())
        {
            let x_ptr = x.buf.ptr_at(x.offset);
            let yq = q_out.buf.ptr_at(q_out.offset);
            let yk = k_out.buf.ptr_at(k_out.offset);
            let yv = v_out.buf.ptr_at(v_out.offset);
            let yg = g_out.buf.ptr_at(g_out.offset);
            let q_w = wq_nv.out_dim as u32;
            let kv_w = wk_nv.out_dim as u32;
            let h = wq_nv.in_dim as u32;
            if m == 1 {
                let gx = q_w.div_ceil(4) * 2 + kv_w.div_ceil(4) * 2;
                let mut a = HipArgs::default();
                a.ptr(x_ptr)
                    .ptr(wq_nv.w_u8.ptr())
                    .ptr(wq_nv.sc_u8.ptr())
                    .ptr(wk_nv.w_u8.ptr())
                    .ptr(wk_nv.sc_u8.ptr())
                    .ptr(wv_nv.w_u8.ptr())
                    .ptr(wv_nv.sc_u8.ptr())
                    .ptr(wg_nv.w_u8.ptr())
                    .ptr(wg_nv.sc_u8.ptr())
                    .ptr(yq)
                    .ptr(yk)
                    .ptr(yv)
                    .ptr(yg)
                    .f32(wq_nv.gs2)
                    .f32(wk_nv.gs2)
                    .f32(wv_nv.gs2)
                    .f32(wg_nv.gs2)
                    .u32(q_w)
                    .u32(kv_w)
                    .u32(h);
                // SAFETY: Matches `laminar_gemv_nvfp4_qkvg_bf16`.
                return unsafe {
                    a.launch(&self.rt, nv.gemv_nvfp4_qkvg, [gx, 1, 1], [128, 1, 1], 0)
                };
            }
            if m >= 64
                && !ctx.is_dflash
                && self.use_w4a8_prefill
                && let Some(w4a8) = self.kernels.w4a8.as_ref()
            {
                self.launch_quant_act_fp8(x_ptr, m, wq_nv.in_dim)?;
                let gx = q_w.div_ceil(128) * 2 + kv_w.div_ceil(128) * 2;
                let gy = (m as u32).div_ceil(128);
                let mut a = HipArgs::default();
                a.ptr(self.act_fp8.ptr())
                    .ptr(self.act_fp8_scale.ptr())
                    .ptr(wq_nv.w_u8.ptr())
                    .ptr(wq_nv.sc_u8.ptr())
                    .ptr(wk_nv.w_u8.ptr())
                    .ptr(wk_nv.sc_u8.ptr())
                    .ptr(wv_nv.w_u8.ptr())
                    .ptr(wv_nv.sc_u8.ptr())
                    .ptr(wg_nv.w_u8.ptr())
                    .ptr(wg_nv.sc_u8.ptr())
                    .ptr(yq)
                    .ptr(yk)
                    .ptr(yv)
                    .ptr(yg)
                    .f32(wq_nv.gs2)
                    .f32(wk_nv.gs2)
                    .f32(wv_nv.gs2)
                    .f32(wg_nv.gs2)
                    .u32(m as u32)
                    .u32(q_w)
                    .u32(kv_w)
                    .u32(h);
                // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_qkvg_bf16`.
                return unsafe {
                    a.launch(
                        &self.rt,
                        w4a8.gemm_nvfp4_w4a8_prefill_qkvg,
                        [gx, gy, 1],
                        [256, 1, 1],
                        0,
                    )
                };
            }
            let (func, gx, gy, bx) = if m >= 64 {
                (
                    nv.gemm_nvfp4_prefill_qkvg,
                    q_w.div_ceil(128) * 2 + kv_w.div_ceil(128) * 2,
                    (m as u32).div_ceil(128),
                    256,
                )
            } else {
                (
                    nv.gemm_nvfp4_qkvg,
                    q_w.div_ceil(64) * 2 + kv_w.div_ceil(64) * 2,
                    (m as u32).div_ceil(16),
                    128,
                )
            };
            let mut a = HipArgs::default();
            a.ptr(x_ptr)
                .ptr(wq_nv.w_u8.ptr())
                .ptr(wq_nv.sc_u8.ptr())
                .ptr(wk_nv.w_u8.ptr())
                .ptr(wk_nv.sc_u8.ptr())
                .ptr(wv_nv.w_u8.ptr())
                .ptr(wv_nv.sc_u8.ptr())
                .ptr(wg_nv.w_u8.ptr())
                .ptr(wg_nv.sc_u8.ptr())
                .ptr(yq)
                .ptr(yk)
                .ptr(yv)
                .ptr(yg)
                .f32(wq_nv.gs2)
                .f32(wk_nv.gs2)
                .f32(wv_nv.gs2)
                .f32(wg_nv.gs2)
                .u32(m as u32)
                .u32(q_w)
                .u32(kv_w)
                .u32(h);
            // SAFETY: Matches `laminar_gemm_nvfp4{_prefill}_qkvg_bf16`.
            return unsafe { a.launch(&self.rt, func, [gx, gy, 1], [bx, 1, 1], 0) };
        }
        let _ = self.linear(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear(x, wv, v_out, m, false, ctx)?;
        if let Some(w_gate) = wg {
            let _ = self.linear(x, w_gate, g_out, m, false, ctx)?;
        }
        Ok(())
    }

    fn linear_nvfp4_qkv(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &Nvfp4Linear<Self::Buf>,
        wk: &Nvfp4Linear<Self::Buf>,
        wv: &Nvfp4Linear<Self::Buf>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        if m > 1
            && let Some(nv) = self.kernels.nvfp4.as_ref()
        {
            let q_w = wq.out_dim as u32;
            let kv_w = wk.out_dim as u32;
            let gx = q_w.div_ceil(64) + kv_w.div_ceil(64) * 2;
            let gy = (m as u32).div_ceil(16);
            let yq = q_out.buf.ptr_at(q_out.offset);
            let mut a = HipArgs::default();
            a.ptr(x.buf.ptr_at(x.offset))
                .ptr(wq.w_u8.ptr())
                .ptr(wq.sc_u8.ptr())
                .ptr(wk.w_u8.ptr())
                .ptr(wk.sc_u8.ptr())
                .ptr(wv.w_u8.ptr())
                .ptr(wv.sc_u8.ptr())
                .ptr(wq.w_u8.ptr())
                .ptr(wq.sc_u8.ptr())
                .ptr(yq)
                .ptr(k_out.buf.ptr_at(k_out.offset))
                .ptr(v_out.buf.ptr_at(v_out.offset))
                .ptr(yq)
                .f32(wq.gs2)
                .f32(wk.gs2)
                .f32(wv.gs2)
                .f32(wq.gs2)
                .u32(m as u32)
                .u32(q_w)
                .u32(kv_w)
                .u32(wq.in_dim as u32);
            // SAFETY: Matches `laminar_gemm_nvfp4_qkvg_bf16`; grid covers `[0..blk_q + 2*blk_kv)`.
            return unsafe { a.launch(&self.rt, nv.gemm_nvfp4_qkvg, [gx, gy, 1], [128, 1, 1], 0) };
        }
        let _ = self.linear_nvfp4(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear_nvfp4(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear_nvfp4(x, wv, v_out, m, false, ctx)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches fused gate+up+SwiGLU across GEMV, W4A8/W4A16 prefill, and small-M WMMA"
    )]
    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<bool> {
        let Some(nv) = self.kernels.nvfp4.as_ref() else {
            return Ok(false);
        };
        let x_ptr = x.buf.ptr_at(x.offset);
        let y_ptr = out.buf.ptr_at(out.offset);
        let inter = w_gate.out_dim as u32;
        let h = w_gate.in_dim as u32;
        if m == 1 {
            let mut a = HipArgs::default();
            a.ptr(x_ptr)
                .ptr(w_gate.w_u8.ptr())
                .ptr(w_gate.sc_u8.ptr())
                .ptr(w_up.w_u8.ptr())
                .ptr(w_up.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w_gate.gs2)
                .f32(w_up.gs2)
                .u32(inter)
                .u32(h);
            // SAFETY: Matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemv_nvfp4_gate_up_swiglu,
                    [inter.div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                )?;
            }
        } else if m >= 64
            && !ctx.is_dflash
            && self.use_w4a8_prefill
            && let Some(w4a8) = self.kernels.w4a8.as_ref()
        {
            self.launch_quant_act_fp8(x_ptr, m, w_gate.in_dim)?;
            let mut a = HipArgs::default();
            a.ptr(self.act_fp8.ptr())
                .ptr(self.act_fp8_scale.ptr())
                .ptr(w_gate.w_u8.ptr())
                .ptr(w_gate.sc_u8.ptr())
                .ptr(w_up.w_u8.ptr())
                .ptr(w_up.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w_gate.gs2)
                .f32(w_up.gs2)
                .u32(m as u32)
                .u32(inter)
                .u32(h);
            // SAFETY: Matches `laminar_gemm_nvfp4_w4a8_prefill_gate_up_swiglu_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    w4a8.gemm_nvfp4_w4a8_prefill_gate_up_swiglu,
                    [inter.div_ceil(64), (m as u32).div_ceil(128), 1],
                    [256, 1, 1],
                    0,
                )?;
            }
        } else if m >= 64 && !ctx.is_dflash {
            let mut a = HipArgs::default();
            a.ptr(x_ptr)
                .ptr(w_gate.w_u8.ptr())
                .ptr(w_gate.sc_u8.ptr())
                .ptr(w_up.w_u8.ptr())
                .ptr(w_up.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w_gate.gs2)
                .f32(w_up.gs2)
                .u32(m as u32)
                .u32(inter)
                .u32(h);
            // SAFETY: Matches `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemm_nvfp4_prefill_gate_up_swiglu,
                    [inter.div_ceil(64), (m as u32).div_ceil(128), 1],
                    [256, 1, 1],
                    0,
                )?;
            }
        } else {
            let mut a = HipArgs::default();
            a.ptr(x_ptr)
                .ptr(w_gate.w_u8.ptr())
                .ptr(w_gate.sc_u8.ptr())
                .ptr(w_up.w_u8.ptr())
                .ptr(w_up.sc_u8.ptr())
                .ptr(y_ptr)
                .f32(w_gate.gs2)
                .f32(w_up.gs2)
                .u32(m as u32)
                .u32(inter)
                .u32(h);
            // SAFETY: Matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16`.
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemm_nvfp4_gate_up_swiglu,
                    [inter.div_ceil(32), (m as u32).div_ceil(16), 1],
                    [128, 1, 1],
                    0,
                )?;
            }
        }
        Ok(true)
    }

    fn lm_head_nvfp4_f32(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        logits_f32: BufSlice<'_, Self::Buf>,
        m: usize,
        vocab: usize,
        hidden: usize,
        out_mul: f32,
        softcap: f32,
        _ctx: LinearCtx,
    ) -> Result<()> {
        let nv = self
            .kernels
            .nvfp4
            .as_ref()
            .context("NVFP4 lm_head requires NVFP4 ROCm kernels")?;
        let (gx, gy) = if m == 1 {
            ((vocab as u32).div_ceil(4), 1u32)
        } else {
            ((vocab as u32).div_ceil(64), (m as u32).div_ceil(16))
        };
        let mut a = HipArgs::default();
        a.ptr(x.buf.ptr_at(x.offset))
            .ptr(w.w_u8.ptr())
            .ptr(w.sc_u8.ptr())
            .ptr(logits_f32.buf.ptr_at(logits_f32.offset))
            .f32(w.gs2)
            .f32(out_mul)
            .f32(softcap)
            .u32(m as u32)
            .u32(vocab as u32)
            .u32(hidden as u32);
        // SAFETY: Matches `laminar_lm_head_nvfp4_f32`.
        unsafe { a.launch(&self.rt, nv.lm_head_nvfp4, [gx, gy, 1], [128, 1, 1], 0) }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16_small_n(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let Some(df) = self.kernels.dflash.as_ref() else {
            return self.gemm_bf16(x, w, y, m, n, k);
        };
        let mut a = HipArgs::default();
        a.ptr(x.buf.ptr_at(x.offset))
            .ptr(w.buf.ptr_at(w.offset))
            .ptr(y.buf.ptr_at(y.offset))
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_gemm_bf16_small_n`.
        unsafe {
            a.launch(
                &self.rt,
                df.gemm_bf16_small_n,
                [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
                [256, 1, 1],
                0,
            )
        }
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let func = self
            .kernels
            .gemm_bf16
            .context("BF16 GEMM requires laminar_gemm_bf16")?;
        let mut a = HipArgs::default();
        a.ptr(x.buf.ptr_at(x.offset))
            .ptr(w.buf.ptr_at(w.offset))
            .ptr(y.buf.ptr_at(y.offset))
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_gemm_bf16`.
        unsafe {
            a.launch(
                &self.rt,
                func,
                [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
                [128, 1, 1],
                0,
            )
        }
    }

    fn graphs_enabled(&self) -> bool {
        self.graph_enabled
    }

    fn run_or_capture_decode_graph<F>(
        &mut self,
        key: DecodeGraphKey,
        _pos0: usize,
        record: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut Self) -> Result<()>,
    {
        if let Some(graph) = self.decode_graphs.get(&key) {
            return self.rt.launch_graph(graph);
        }
        let rt = Arc::clone(&self.rt);
        let graph = rt.capture_graph(|_rt| record(self))?;
        self.rt.launch_graph(&graph)?;
        self.decode_graphs.insert(key, graph);
        Ok(())
    }
}

// ============================================================================
// Public Type Aliases & Loaders (100% API-Compatible)
// ============================================================================

/// Live native AMD ROCm / HIP backend for [`GenericDecoderEngine`].
pub type RocmDecoderBackend = LaminarDecoderBackend<RocmDriver>;

/// Complete native AMD ROCm / HIP runtime for any dense, Mamba-2, or MoE [`DecoderArchSpec`]
/// checkpoint.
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
        let cap = backend.state.capacity;
        let max_chunk = backend.state.max_chunk;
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
        reason = "compiles canonical HIP bundle before Arc-wrapping RocmRuntime and assembling unified backend"
    )]
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let spec = load_and_validate_dense_gqa_spec(model_dir)?;
        let stage = resolve_stage(&spec, opts.stage)?;
        let dev_id = if opts.device_ordinal == 0 {
            None
        } else {
            Some(i32::try_from(opts.device_ordinal).context("ROCm device_ordinal out of range")?)
        };
        let mut rt = RocmRuntime::new(dev_id).context("initializing AMD ROCm HIP runtime")?;
        let (index, _scheme) = open_decoder_checkpoint(model_dir, &spec)?;
        let dims = DecoderDimSummary::from_spec_range(&spec, stage, opts.kv_mode);

        let has_weighted_qk_norm =
            spec.layers[stage.start_layer..stage.end_layer]
                .iter()
                .any(|l| {
                    matches!(
                        l.mixer,
                        MixerSpec::GqaAttn {
                            qk_norm: QkNormSpec::RmsNorm {
                                norm_kind: NormKind::Standard,
                                ..
                            },
                            ..
                        }
                    )
                });
        let ckpt_has_nvfp4 = index
            .tensors()
            .any(|(n, _)| n.ends_with(".weight_scale_2") || n.ends_with(".weight_scale"));
        let mut bundle_spec = canonical_bundle_spec_for_generic_decoder_with_options(
            &spec,
            ckpt_has_nvfp4,
            !ckpt_has_nvfp4 || opts.dflash_dir.is_some(),
            if dims.has_nvfp4_kv {
                CanonicalKvPrecision::HybridBf16Nvfp4
            } else {
                CanonicalKvPrecision::Bf16
            },
            true,
            true,
            false,
            opts.dflash_dir.is_some() || has_weighted_qk_norm,
        );
        bundle_spec.include_mamba2 = dims.has_mamba2;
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

        // Compile canonical HIP kernel bundle BEFORE wrapping `rt` in `Arc`.
        let kernels = GenericRocmKernels::compile(&mut rt, &bundle_spec)?;
        let rt = Arc::new(rt);
        let alloc = RocmAllocator {
            rt: Arc::clone(&rt),
        };
        ROCM_GTT_OVERFLOW_BYTES.store(0, Ordering::Relaxed);

        let loaded = load_stage_checkpoint(
            model_dir,
            opts,
            &alloc,
            siphon::arch_spec::TpShard::NONE,
            false,
            true,
            false,
            false,
            false,
            "RocmDecoderBackend",
            &[],
        )?;

        let capacity = opts.capacity.max(1);
        let max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, capacity, true);
        let act_k_max = loaded
            .spec
            .hidden
            .max(loaded.dims.max_q_w)
            .max(loaded.dims.max_inter)
            .max(16);
        let use_w4a8_prefill = std::env::var("SIPHON_ROCM_NO_W4A8").as_deref() != Ok("1");
        let graph_enabled = std::env::var("SIPHON_ROCM_NO_GRAPH").as_deref() != Ok("1");
        let act_fp8 = RocmBuffer::alloc_zeros(&rt, (max_chunk * act_k_max).max(16))?;
        let act_fp8_scale = RocmBuffer::alloc_zeros(&rt, (max_chunk * 4).max(16))?;

        let driver = RocmDriver {
            rt,
            kernels,
            act_fp8,
            act_fp8_scale,
            use_w4a8_prefill,
            graph_enabled,
            decode_graphs: HashMap::new(),
        };
        let backend = Self::assemble(driver, loaded, opts, t0)?;
        let gtt_bytes = ROCM_GTT_OVERFLOW_BYTES.load(Ordering::Relaxed);
        if gtt_bytes > 0 {
            eprintln!(
                "[generic-rocm] GTT overflow: {:.1} MiB",
                gtt_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder_engine::GenericCpuDecoderModel;
    use siphon::BatchModel;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end live AMD GPU parity test across Qwen3, Muse Glimmer B1/B2, and Nemotron-H Mamba-2"
    )]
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

        // 3. Continuous batching (B=2 GPU batched decode) parity on Muse Glimmer NVFP4
        let prompt2 = vec![3u32, 11, 17, 23];
        let c1 = cpu_nv
            .prefill_slot(1, &prompt2, siphon::SamplingParams::GREEDY)
            .expect("cpu slot1 prefill");
        let r1 = rocm_nv
            .prefill_slot(1, &prompt2, siphon::SamplingParams::GREEDY)
            .expect("rocm slot1 prefill");
        assert_eq!(c1, r1, "ROCm vs CPU NVFP4 slot1 prefill mismatch");
        let mut t0 = tok;
        let mut t1 = c1;
        for step in 0..3 {
            let ct = cpu_nv
                .step_batch(
                    &[0, 1],
                    &[t0, t1],
                    &[
                        siphon::SamplingParams::GREEDY,
                        siphon::SamplingParams::GREEDY,
                    ],
                )
                .expect("cpu b2 step");
            let rt = rocm_nv
                .step_batch(
                    &[0, 1],
                    &[t0, t1],
                    &[
                        siphon::SamplingParams::GREEDY,
                        siphon::SamplingParams::GREEDY,
                    ],
                )
                .expect("rocm b2 step");
            assert_eq!(
                ct, rt,
                "ROCm vs CPU NVFP4 B=2 batched decode mismatch at step {step}"
            );
            t0 = ct[0];
            t1 = ct[1];
        }

        // 4. Synthetic Nemotron-H Mamba-2 + ReLU² MoE + Mamba-2 prefix snapshot parity
        let dir_nemo = tempfile::tempdir().expect("tempdir nemotron_h");
        crate::decoder_engine::cpu::tests::build_synthetic_nemotron_h_checkpoint(dir_nemo.path());
        let nemo_prompt = [1u32, 5, 9, 13, 17, 21];
        let mut cpu_nemo =
            GenericCpuDecoderModel::load(dir_nemo.path(), 128, 2).expect("load nemotron_h CPU");
        let ref_logits = cpu_nemo
            .prefill(&nemo_prompt)
            .expect("cpu nemotron prefill");
        let mut cur = ref_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        let mut ref_tokens = vec![cur];
        for _ in 0..6 {
            cur = cpu_nemo
                .step_batch_tokens(&[0], &[cur], &[siphon::SamplingParams::GREEDY])
                .expect("cpu nemotron step")[0];
            ref_tokens.push(cur);
        }
        let mut rocm_nemo =
            GenericRocmDecoderModel::load(dir_nemo.path(), 128, 2).expect("load nemotron_h ROCm");
        crate::decoder_engine::cpu::tests::verify_nemotron_h_backend(
            "ROCm",
            &mut rocm_nemo,
            &nemo_prompt,
            &ref_logits,
            &ref_tokens,
        );
    }

    #[test]
    fn resolve_rocm_jit_override_prefers_hsaco_over_hip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sym = "laminar_gemv_nvfp4_bf16";
        assert!(resolve_rocm_jit_override(dir.path(), sym).is_none());

        let hip_path = dir.path().join(format!("{sym}.hip"));
        std::fs::write(&hip_path, "// hip override").expect("write hip");
        assert_eq!(
            resolve_rocm_jit_override(dir.path(), sym),
            Some((hip_path, false))
        );

        let hsaco_path = dir.path().join(format!("{sym}.hsaco"));
        std::fs::write(&hsaco_path, b"\x7fELF").expect("write hsaco");
        assert_eq!(
            resolve_rocm_jit_override(dir.path(), sym),
            Some((hsaco_path, true))
        );
    }
}
