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

use std::{
    collections::HashMap,
    ffi::c_void,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::rocm::{CapturedHipGraph, HipDevicePtr, HipFunction, HipModule, RocmRuntime};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, MoeActivation, NormKind, PosEncSpec,
    QkNormSpec, RouterKind, SamplingParams,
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
    dflash2_generic::{Dflash2DraftStep, Dflash2Spec, Dflash2VerifyOutcome},
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{
        DeviceBuffer, GenericAttnWeights, GenericDenseFfnWeights, GenericFfnWeights,
        GenericLayerWeights, GenericMamba2Weights, GenericMixerWeights, GenericMoeWeights,
        LinearWeight, Nvfp4Linear, StackedExpertWeights,
    },
    weight_loader::{DeviceAllocator, HostEmbedTable},
};

use super::{
    common::{
        AttnGeom, DecoderDimSummary, DecoderScratchSizes, LoadedDecoderWeights,
        decoder_weight_bytes, load_and_validate_dense_gqa_spec, load_decoder_core_weights,
        need_sep_mlp, open_decoder_checkpoint, resolve_prefill_chunk, resolve_stage,
    },
    dflash_rocm::{Dflash2RocmState, DflashRocmCtx, DflashRocmKernels},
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

/// RAII device VRAM (or zero-copy PCIe GTT overflow) allocation owned by a shared [`RocmRuntime`].
pub struct RocmBuffer {
    rt: Arc<RocmRuntime>,
    ptr: HipDevicePtr,
    host_mapped: usize,
    len: usize,
}

static ROCM_GTT_OVERFLOW_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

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
            ROCM_GTT_OVERFLOW_BYTES.fetch_add(alloc_bytes, std::sync::atomic::Ordering::Relaxed);
            return Ok((ptr, 0));
        }
        let (host_ptr, dev_ptr) = rt
            .alloc_host_mapped(alloc_bytes)
            .context("zero-copy GTT fallback allocation failed")?;
        ROCM_GTT_OVERFLOW_BYTES.fetch_add(alloc_bytes, std::sync::atomic::Ordering::Relaxed);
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

pub(super) struct RocmAllocator {
    pub(super) rt: Arc<RocmRuntime>,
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
pub(super) struct HipArgs {
    storage: Vec<HipArg>,
}

impl HipArgs {
    #[inline]
    pub(super) fn ptr(&mut self, p: HipDevicePtr) -> &mut Self {
        self.storage.push(HipArg::Ptr(p));
        self
    }

    #[inline]
    pub(super) fn u32(&mut self, v: u32) -> &mut Self {
        self.storage.push(HipArg::U32(v));
        self
    }

    #[inline]
    pub(super) fn i32(&mut self, v: i32) -> &mut Self {
        self.storage.push(HipArg::I32(v));
        self
    }

    #[inline]
    pub(super) fn f32(&mut self, v: f32) -> &mut Self {
        self.storage.push(HipArg::F32(v));
        self
    }

    /// Launches `func` on `rt` with the packed arguments.
    ///
    /// # Safety
    /// Argument order, types, and buffer lifetimes must match `func`'s HIP C++ signature.
    pub(super) unsafe fn launch(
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

pub(super) struct Nvfp4RocmKernels {
    pub(super) gemv_nvfp4: HipFunction,
    pub(super) gemv_nvfp4_qkvg: HipFunction,
    pub(super) gemv_nvfp4_gate_up_swiglu: HipFunction,
    pub(super) gemm_nvfp4: HipFunction,
    pub(super) gemm_nvfp4_qkvg: HipFunction,
    pub(super) gemm_nvfp4_gate_up_swiglu: HipFunction,
    pub(super) gemm_nvfp4_prefill: HipFunction,
    pub(super) gemm_nvfp4_prefill_qkvg: HipFunction,
    pub(super) gemm_nvfp4_prefill_gate_up_swiglu: HipFunction,
    pub(super) lm_head_nvfp4: HipFunction,
}

pub(super) struct W4a8RocmKernels {
    pub(super) quant_act_fp8_e4m3: HipFunction,
    pub(super) gemm_nvfp4_w4a8_prefill: HipFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_qkvg: HipFunction,
    pub(super) gemm_nvfp4_w4a8_prefill_gate_up_swiglu: HipFunction,
}

pub(super) struct GenericRocmKernels {
    pub(super) rmsnorm_bf16: HipFunction,
    pub(super) post_norm_add_rmsnorm: HipFunction,
    pub(super) swiglu_bf16: HipFunction,
    pub(super) relu2_bf16: HipFunction,
    pub(super) add_inplace_bf16: HipFunction,
    pub(super) argmax_f32: HipFunction,
    pub(super) gemm_bf16: Option<HipFunction>,
    pub(super) nvfp4: Option<Nvfp4RocmKernels>,
    pub(super) w4a8: Option<W4a8RocmKernels>,
    pub(super) qk_norm_rope_kv_bf16: Option<HipFunction>,
    pub(super) qk_norm_kv_nvfp4: Option<HipFunction>,
    pub(super) qk_norm_rope_kv_bf16_batched: Option<HipFunction>,
    pub(super) qk_norm_kv_nvfp4_batched: Option<HipFunction>,
    pub(super) dflash_qk_norm_rope_kv: Option<HipFunction>,
    pub(super) gqa_attn_bf16: Option<HipFunction>,
    pub(super) gqa_attn_bf16_splitk: Option<HipFunction>,
    pub(super) gqa_attn_bf16_batched: Option<HipFunction>,
    pub(super) gqa_attn_bf16_batched_splitk: Option<HipFunction>,
    pub(super) gqa_attn_nvfp4_splitk: Option<HipFunction>,
    pub(super) gqa_attn_nvfp4_splitk_batched: Option<HipFunction>,
    pub(super) gqa_attn_splitk_reduce: Option<HipFunction>,
    pub(super) router_gemm_bf16_f32: Option<HipFunction>,
    pub(super) moe_router_sigmoid_bias: Option<HipFunction>,
    pub(super) moe_router_softmax: Option<HipFunction>,
    pub(super) moe_bf16_w1_relu2: Option<HipFunction>,
    pub(super) moe_nvfp4_w1_relu2: Option<HipFunction>,
    pub(super) moe_bf16_down_combine: Option<HipFunction>,
    pub(super) moe_nvfp4_w2_combine: Option<HipFunction>,
    pub(super) mamba2_conv1d_silu: Option<HipFunction>,
    pub(super) mamba2_ssd_scan: Option<HipFunction>,
    pub(super) mamba_rmsnorm_gated: Option<HipFunction>,
    pub(super) dflash: Option<DflashRocmKernels>,
}

// SAFETY: `HipFunction` handles belong to the loaded module owned by `RocmRuntime` and are safe to
// move across host threads along with `Arc<RocmRuntime>`.
unsafe impl Send for GenericRocmKernels {}
unsafe impl Sync for GenericRocmKernels {}

/// Environment variable pointing to a directory of per-kernel `.hsaco` or `.hip` overrides
/// produced by `laminar jit --arch rocm-gfx1201 --out-dir <dir>` for instant hot-swapping.
pub const ENV_ROCM_JIT_DIR: &str = "SIPHON_ROCM_JIT_DIR";

/// Resolves an optional hot-swap override path inside `jit_dir` for kernel `symbol`,
/// preferring precompiled `<symbol>.hsaco` over `<symbol>.hip` source.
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

/// Loads `symbol` from an optional `SIPHON_ROCM_JIT_DIR` override (`.hsaco` or `.hip`),
/// falling back to `default_module` when no override file exists.
pub(super) fn load_rocm_kernel_with_jit_override(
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

        let selected: std::collections::BTreeSet<&'static str> =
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
            dflash: if bundle_spec.include_dflash {
                Some(DflashRocmKernels::load(rt, module, jit_dir_ref)?)
            } else {
                None
            },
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
    Mamba2State {
        slots: Vec<(RocmBuffer, RocmBuffer)>,
        conv_slot_bytes: usize,
        ssm_slot_bytes: usize,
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
    mamba_proj_buf: RocmBuffer,
    mamba_conv_out: RocmBuffer,
    mamba_ssm_out: RocmBuffer,
    mamba_norm_out: RocmBuffer,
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
    dflash: Option<Dflash2RocmState>,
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
        let kernels = GenericRocmKernels::compile(&mut rt, &bundle_spec)?;
        let rt = Arc::new(rt);
        let alloc = RocmAllocator {
            rt: Arc::clone(&rt),
        };

        ensure!(
            !dims.has_mistral5_ops(),
            "RocmDecoderBackend does not yet support Mistral 5 frontier ops (`{}`)",
            spec.arch_name
        );
        let LoadedDecoderWeights {
            layers,
            final_norm,
            final_read_logit: _,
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
        let mut max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, capacity, true);
        if opts.dflash_dir.is_some() && capacity <= 2048 {
            max_chunk = max_chunk.min(256);
        }
        let swa_ring_cap = if dims.max_window > 0 {
            dims.max_window + siphon::SWA_RING_EXTRA
        } else {
            0
        };
        let swa_slot_bytes = swa_ring_cap * dims.max_kv_w * 2;
        ROCM_GTT_OVERFLOW_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);

        // Allocate per-layer KV caches FIRST so 100% of target weights + KV + scratch stay in GDDR6 VRAM.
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
                MixerSpec::Mamba2 {
                    num_heads,
                    head_dim,
                    ssm_state_size,
                    n_groups,
                    conv_kernel,
                    ..
                } => {
                    let conv_dim = num_heads * head_dim + 2 * n_groups * ssm_state_size;
                    let conv_slot_bytes = conv_dim * conv_kernel.saturating_sub(1) * 4;
                    let ssm_slot_bytes = num_heads * head_dim * ssm_state_size * 4;
                    let mut slots = Vec::with_capacity(max_batch);
                    for _ in 0..max_batch {
                        slots.push((
                            RocmBuffer::alloc_zeros(&rt, conv_slot_bytes)?,
                            RocmBuffer::alloc_zeros(&rt, ssm_slot_bytes)?,
                        ));
                    }
                    kv_caches.push(RocmLayerKv::Mamba2State {
                        slots,
                        conv_slot_bytes,
                        ssm_slot_bytes,
                    });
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
        let max_part_slots = (max_batch * MAX_ROCM_ATTN_SPLITS as usize).max(max_chunk);
        let part_o_bytes = (max_part_slots * dims.max_n_q.max(1) * dims.max_hd.max(1) * 4).max(16);
        let part_ml_bytes = (max_part_slots * dims.max_n_q.max(1) * 8).max(16);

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

        // Allocate target scratch buffers BEFORE loading DFlash-2 so 100% of target hot buffers
        // stay in GDDR6 VRAM, and only the optional DFlash-2 overflow tail ever touches GTT.
        let residual = RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?;
        let normed = RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?;
        let act_fp8 = RocmBuffer::alloc_zeros(&rt, (max_chunk * act_k_max).max(16))?;
        let act_fp8_scale = RocmBuffer::alloc_zeros(&rt, (max_chunk * 4).max(16))?;
        let q_buf = RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?;
        let k_buf = RocmBuffer::alloc_zeros(&rt, scratch.kv_bytes)?;
        let v_buf = RocmBuffer::alloc_zeros(&rt, scratch.kv_bytes)?;
        let gate_buf = RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?;
        let attn_out = RocmBuffer::alloc_zeros(&rt, scratch.q_bytes)?;
        let attn_part_o = RocmBuffer::alloc_zeros(&rt, part_o_bytes)?;
        let attn_part_ml = RocmBuffer::alloc_zeros(&rt, part_ml_bytes)?;
        let sub_out = RocmBuffer::alloc_zeros(&rt, scratch.hidden_bytes)?;
        let mlp_gate_buf = RocmBuffer::alloc_zeros(&rt, scratch.mlp_sep_bytes)?;
        let mlp_up_buf = RocmBuffer::alloc_zeros(&rt, scratch.mlp_sep_bytes)?;
        let mlp_act = RocmBuffer::alloc_zeros(&rt, scratch.mlp_act_bytes)?;
        let moe_router_logits = RocmBuffer::alloc_zeros(&rt, scratch.moe_router_logits_bytes)?;
        let moe_topk_ids = RocmBuffer::alloc_zeros(&rt, scratch.moe_topk_bytes)?;
        let moe_topk_weights = RocmBuffer::alloc_zeros(&rt, scratch.moe_topk_bytes)?;
        let moe_expert_hidden = RocmBuffer::alloc_zeros(&rt, scratch.moe_expert_hidden_bytes)?;
        let moe_shared_out = RocmBuffer::alloc_zeros(&rt, scratch.moe_shared_bytes)?;
        let mamba_proj_buf = RocmBuffer::alloc_zeros(&rt, scratch.mamba_proj_bytes)?;
        let mamba_conv_out = RocmBuffer::alloc_zeros(&rt, scratch.mamba_conv_bytes)?;
        let mamba_ssm_out = RocmBuffer::alloc_zeros(&rt, scratch.mamba_din_bytes)?;
        let mamba_norm_out = RocmBuffer::alloc_zeros(&rt, scratch.mamba_din_bytes)?;
        let logits_bf16 = RocmBuffer::alloc_zeros(&rt, scratch.logits_bf16_bytes)?;
        let logits_f32 = RocmBuffer::alloc_zeros(&rt, scratch.logits_f32_bytes)?;
        let argmax_ids = RocmBuffer::alloc_zeros(&rt, (scratch.logit_rows * 4).max(16))?;
        let batch_pos_ids = RocmBuffer::alloc_zeros(&rt, (MAX_GENERIC_ROCM_BATCH * 4).max(16))?;
        let batch_slot_offsets =
            RocmBuffer::alloc_zeros(&rt, (MAX_GENERIC_ROCM_BATCH * 4).max(16))?;

        let dflash = if let Some(dflash_dir) = opts.dflash_dir {
            Some(Dflash2RocmState::load(
                &rt, &alloc, dflash_dir, &spec, max_chunk, max_batch,
            )?)
        } else {
            None
        };
        let total_weight_bytes =
            total_weight_bytes + dflash.as_ref().map_or(0, Dflash2RocmState::total_bytes);
        let gtt_bytes = ROCM_GTT_OVERFLOW_BYTES.load(std::sync::atomic::Ordering::Relaxed);
        let gtt_suffix = if gtt_bytes > 0 {
            format!(
                ", gtt_overflow={:.1} MiB",
                gtt_bytes as f64 / (1024.0 * 1024.0)
            )
        } else {
            String::new()
        };

        eprintln!(
            "[generic-rocm] loaded {} (layers {}..{}/{}, {}, {:.2} GiB weights, {:.1} MiB embed, hip_graph={}{}) in {:.2}s",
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
            gtt_suffix,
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
            residual,
            normed,
            act_fp8,
            act_fp8_scale,
            q_buf,
            k_buf,
            v_buf,
            gate_buf,
            attn_out,
            attn_part_o,
            attn_part_ml,
            sub_out,
            mlp_gate_buf,
            mlp_up_buf,
            mlp_act,
            moe_router_logits,
            moe_topk_ids,
            moe_topk_weights,
            moe_expert_hidden,
            moe_shared_out,
            mamba_proj_buf,
            mamba_conv_out,
            mamba_ssm_out,
            mamba_norm_out,
            logits_bf16,
            logits_f32,
            host_logits_f32: Vec::new(),
            argmax_ids,
            batch_pos_ids,
            batch_slot_offsets,
            host_embed_scratch: vec![0u8; scratch.hidden_bytes],
            host_pos_bytes: [0u8; MAX_GENERIC_ROCM_BATCH * 4],
            host_off_bytes: [0u8; MAX_GENERIC_ROCM_BATCH * 4],
            decode_graphs: HashMap::new(),
            dflash,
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
            // SAFETY: Matches `laminar_gemm_nvfp4_bf16` (16x64x128 BF16 WMMA, 128 threads).
            unsafe {
                a.launch(
                    &self.rt,
                    nv.gemm_nvfp4,
                    [(w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(16), 1],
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
            let gy = (n_toks as u32).div_ceil(16);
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

        let qk_gpu_ok = matches!(
            g.qk_norm,
            QkNormSpec::Weightless { .. }
                | QkNormSpec::RmsNorm {
                    norm_kind: NormKind::Standard,
                    ..
                }
        );
        let full_rope_ok = g.head_dim <= 512
            && !matches!(
                self.spec.layers[global_l].mixer,
                MixerSpec::GqaAttn {
                    pos_enc: PosEncSpec::Rope {
                        partial_rotary_factor,
                        ..
                    },
                    ..
                } if (partial_rotary_factor - 1.0).abs() > 1e-6
            );

        // Use fast GPU path for single-slot (prefill/decode) when QK-norm + RoPE match canonical GPU ABI.
        if let DecoderKvAddressing::SingleSlot {
            slot,
            pos0,
            global_base,
            global_limit,
        } = kv_mode
            && full_rope_ok
            && qk_gpu_ok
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
                RocmLayerKv::SwaBf16(slots) => {
                    let (kv_k, kv_v) = &slots[slot];
                    let kv_cap = g.window + siphon::SWA_RING_EXTRA;
                    return self.launch_bf16_single_attn(
                        local_l,
                        g,
                        self.q_buf.ptr(),
                        self.k_buf.ptr(),
                        self.v_buf.ptr(),
                        self.gate_buf.ptr(),
                        self.attn_out.ptr(),
                        kv_k.ptr(),
                        kv_v.ptr(),
                        pos0,
                        n_toks,
                        kv_cap,
                        1,
                    );
                }
                RocmLayerKv::GlobalBf16 { k, v } => {
                    let byte_off = global_base * kv_w * 2;
                    return self.launch_bf16_single_attn(
                        local_l,
                        g,
                        self.q_buf.ptr(),
                        self.k_buf.ptr(),
                        self.v_buf.ptr(),
                        self.gate_buf.ptr(),
                        self.attn_out.ptr(),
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

        // Fast GPU continuous-batching path (M > 1 BatchedSlots, zero host DtoH/HtoD attention copies).
        if let DecoderKvAddressing::BatchedSlots {
            slots,
            positions,
            global_bases,
            global_limits,
        } = kv_mode
            && full_rope_ok
            && qk_gpu_ok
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
                    let batch = n_toks as u32;
                    let eps = g.weightless_eps(self.spec.final_norm.eps);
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
                        .u32(batch)
                        .u32(g.n_q as u32)
                        .u32(g.n_kv as u32)
                        .u32(g.head_dim as u32)
                        .f32(eps);
                    // SAFETY: Matches `laminar_qk_norm_kv_append_nvfp4_batched`.
                    unsafe {
                        qa.launch(
                            &self.rt,
                            qk_fn,
                            [(g.n_q + g.n_kv) as u32, batch, 1],
                            [128, 1, 1],
                        )?;
                    }
                    let max_pos = positions.iter().copied().max().unwrap_or(0);
                    let n_splits = bucketed_rocm_attn_splits(max_pos);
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
                        .u32(batch)
                        .u32(g.n_q as u32)
                        .u32(g.n_kv as u32)
                        .u32(g.head_dim as u32)
                        .f32(g.scale)
                        .u32(n_splits);
                    // SAFETY: Matches `laminar_gqa_attn_nvfp4_splitk_batched`.
                    unsafe {
                        sa.launch(
                            &self.rt,
                            sk_fn,
                            [g.n_q as u32, batch, n_splits],
                            [128, 1, 1],
                        )?;
                    }
                    let mut ra = HipArgs::default();
                    ra.ptr(self.attn_part_o.ptr())
                        .ptr(self.attn_part_ml.ptr())
                        .ptr(self.gate_buf.ptr())
                        .ptr(self.attn_out.ptr())
                        .u32(batch)
                        .u32(g.n_q as u32)
                        .u32(g.head_dim as u32)
                        .u32(n_splits)
                        .u32(u32::from(g.output_gate));
                    // SAFETY: Matches `laminar_gqa_attn_splitk_reduce`.
                    unsafe {
                        ra.launch(&self.rt, red_fn, [g.n_q as u32, batch, 1], [128, 1, 1])?;
                    }
                    return Ok(());
                }
                RocmLayerKv::SwaBf16(kv_slots) => {
                    let kv_cap = g.window + siphon::SWA_RING_EXTRA;
                    for t in 0..n_toks {
                        let (kv_k, kv_v) = &kv_slots[slots[t]];
                        let q_off = t * q_w * 2;
                        let kv_off = t * kv_w * 2;
                        self.launch_bf16_single_attn(
                            local_l,
                            g,
                            self.q_buf.ptr_at(q_off),
                            self.k_buf.ptr_at(kv_off),
                            self.v_buf.ptr_at(kv_off),
                            self.gate_buf.ptr_at(q_off),
                            self.attn_out.ptr_at(q_off),
                            kv_k.ptr(),
                            kv_v.ptr(),
                            positions[t],
                            1,
                            kv_cap,
                            1,
                        )?;
                    }
                    return Ok(());
                }
                RocmLayerKv::GlobalBf16 { k, v } => {
                    for t in 0..n_toks {
                        let q_off = t * q_w * 2;
                        let kv_off = t * kv_w * 2;
                        let byte_off = global_bases[t] * kv_w * 2;
                        self.launch_bf16_single_attn(
                            local_l,
                            g,
                            self.q_buf.ptr_at(q_off),
                            self.k_buf.ptr_at(kv_off),
                            self.v_buf.ptr_at(kv_off),
                            self.gate_buf.ptr_at(q_off),
                            self.attn_out.ptr_at(q_off),
                            k.ptr_at(byte_off),
                            v.ptr_at(byte_off),
                            positions[t],
                            1,
                            global_limits[t],
                            0,
                        )?;
                    }
                    return Ok(());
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
        reason = "BF16 GQA kernel ABI arguments across QK-norm (weightless or weighted) + Split-K + direct attention"
    )]
    fn launch_bf16_single_attn(
        &self,
        local_l: usize,
        g: AttnGeom,
        q_ptr: HipDevicePtr,
        k_ptr: HipDevicePtr,
        v_ptr: HipDevicePtr,
        gate_ptr: HipDevicePtr,
        out_ptr: HipDevicePtr,
        kv_k: HipDevicePtr,
        kv_v: HipDevicePtr,
        pos0: usize,
        n_toks: usize,
        kv_cap: usize,
        is_ring: u32,
    ) -> Result<()> {
        match g.qk_norm {
            QkNormSpec::Weightless { .. } => {
                let qk_fn = self
                    .kernels
                    .qk_norm_rope_kv_bf16
                    .context("missing laminar_qk_norm_rope_kv_append_bf16")?;
                let eps = g.weightless_eps(self.spec.final_norm.eps);
                let mut qa = HipArgs::default();
                qa.ptr(q_ptr)
                    .ptr(k_ptr)
                    .ptr(v_ptr)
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
            }
            QkNormSpec::RmsNorm { eps, .. } => {
                let qk_fn = self.kernels.dflash_qk_norm_rope_kv.context(
                    "missing laminar_dflash_qk_norm_rope_kv_append for weighted QK-norm",
                )?;
                let GenericMixerWeights::GqaAttn(ref attn) = self.layers[local_l].mixer else {
                    unreachable!("validated GqaAttn");
                };
                let qnw = attn.q_norm.as_ref().context("missing q_norm weight")?;
                let knw = attn.k_norm.as_ref().context("missing k_norm weight")?;
                let mut qa = HipArgs::default();
                qa.ptr(q_ptr)
                    .ptr(k_ptr)
                    .ptr(v_ptr)
                    .ptr(qnw.ptr())
                    .ptr(knw.ptr())
                    .ptr(kv_k)
                    .ptr(kv_v)
                    .u32(pos0 as u32)
                    .u32(n_toks as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(eps)
                    .f32(g.rope_theta)
                    .u32(kv_cap as u32)
                    .u32(1)
                    .u32(1);
                // SAFETY: Matches `laminar_dflash_qk_norm_rope_kv_append` (BlockIr block=64).
                unsafe {
                    qa.launch(
                        &self.rt,
                        qk_fn,
                        [(g.n_q + g.n_kv) as u32, n_toks as u32, 1],
                        [64, 1, 1],
                    )?;
                }
            }
            other => bail!("launch_bf16_single_attn does not handle QkNormSpec::{other:?}"),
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
            sa.ptr(q_ptr)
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
                .ptr(gate_ptr)
                .ptr(out_ptr)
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
        aa.ptr(q_ptr)
            .ptr(kv_k)
            .ptr(kv_v)
            .ptr(gate_ptr)
            .ptr(out_ptr)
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
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "executes Mamba-2 SSM layer on AMD ROCm GPU across SingleSlot and BatchedSlots"
    )]
    fn run_layer_mamba2(
        &self,
        local_l: usize,
        mw: &GenericMamba2Weights<RocmBuffer>,
        num_heads: usize,
        head_dim: usize,
        ssm_state_size: usize,
        n_groups: usize,
        conv_kernel: usize,
        norm_group_size: usize,
        dt_limit: (f32, f32),
        n_toks: usize,
        kv_mode: DecoderKvAddressing<'_>,
    ) -> Result<()> {
        let h = self.spec.hidden;
        let d_inner = num_heads * head_dim;
        let norm_eps = self.spec.layers[self.stage.start_layer + local_l]
            .pre_mixer_norm
            .unwrap_or(self.spec.final_norm)
            .eps;
        let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
        let proj_dim = d_inner + conv_dim + num_heads;
        let conv_fn = self
            .kernels
            .mamba2_conv1d_silu
            .context("missing laminar_mamba2_conv1d_silu")?;
        let scan_fn = self
            .kernels
            .mamba2_ssd_scan
            .context("missing laminar_mamba2_ssd_scan")?;
        let norm_fn = self
            .kernels
            .mamba_rmsnorm_gated
            .context("missing laminar_mamba_rmsnorm_gated_bf16")?;
        let RocmLayerKv::Mamba2State { ref slots, .. } = self.kv_caches[local_l] else {
            bail!("Mamba2 layer missing RocmLayerKv::Mamba2State");
        };

        self.launch_linear(
            self.normed.ptr(),
            &mw.in_proj,
            self.mamba_proj_buf.ptr(),
            n_toks,
            proj_dim,
            h,
        )?;

        let run_slice = |slot: usize, pos0: usize, row_start: usize, rows: usize| -> Result<()> {
            let (conv_st, ssm_st) = &slots[slot];
            if pos0 == 0 {
                self.rt.memset_zero(conv_st.ptr(), conv_st.byte_len())?;
                self.rt.memset_zero(ssm_st.ptr(), ssm_st.byte_len())?;
            }
            let proj_ptr = self.mamba_proj_buf.ptr_at(row_start * proj_dim * 2);
            let conv_out_ptr = self.mamba_conv_out.ptr_at(row_start * conv_dim * 2);
            let ssm_out_ptr = self.mamba_ssm_out.ptr_at(row_start * d_inner * 2);
            let norm_out_ptr = self.mamba_norm_out.ptr_at(row_start * d_inner * 2);

            let mut ca = HipArgs::default();
            ca.ptr(proj_ptr)
                .ptr(mw.conv1d_w.ptr())
                .ptr(mw.conv1d_b.ptr())
                .ptr(conv_st.ptr())
                .ptr(conv_out_ptr)
                .u32(rows as u32)
                .u32(conv_dim as u32)
                .u32(conv_kernel as u32)
                .u32(proj_dim as u32)
                .u32(d_inner as u32)
                .u32(u32::from(mw.has_conv_bias));
            // SAFETY: Matches `laminar_mamba2_conv1d_silu`.
            unsafe {
                ca.launch(
                    &self.rt,
                    conv_fn,
                    [(conv_dim as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                )?;
            }

            let mut sa = HipArgs::default();
            sa.ptr(conv_out_ptr)
                .ptr(proj_ptr)
                .ptr(mw.dt_bias.ptr())
                .ptr(mw.a_neg.ptr())
                .ptr(mw.d_skip.ptr())
                .ptr(ssm_st.ptr())
                .ptr(ssm_out_ptr)
                .u32(rows as u32)
                .u32(num_heads as u32)
                .u32(head_dim as u32)
                .u32(ssm_state_size as u32)
                .u32(n_groups as u32)
                .u32(proj_dim as u32)
                .u32((d_inner + conv_dim) as u32)
                .f32(dt_limit.0)
                .f32(dt_limit.1);
            // SAFETY: Matches `laminar_mamba2_ssd_scan`.
            unsafe {
                sa.launch(
                    &self.rt,
                    scan_fn,
                    [(head_dim as u32).div_ceil(4), num_heads as u32, 1],
                    [128, 1, 1],
                )?;
            }

            let mut na = HipArgs::default();
            na.ptr(ssm_out_ptr)
                .ptr(proj_ptr)
                .ptr(mw.norm_w.ptr())
                .ptr(norm_out_ptr)
                .u32(rows as u32)
                .u32(n_groups as u32)
                .u32(norm_group_size as u32)
                .u32(proj_dim as u32)
                .u32(0)
                .f32(norm_eps);
            // SAFETY: Matches `laminar_mamba_rmsnorm_gated_bf16`.
            unsafe {
                na.launch(
                    &self.rt,
                    norm_fn,
                    [n_groups as u32, rows as u32, 1],
                    [256, 1, 1],
                )?;
            }
            Ok(())
        };

        match kv_mode {
            DecoderKvAddressing::SingleSlot { slot, pos0, .. } => run_slice(slot, pos0, 0, n_toks)?,
            DecoderKvAddressing::BatchedSlots {
                slots: b_slots,
                positions: b_pos,
                ..
            } => {
                for (t, (&slot, &pos0)) in b_slots.iter().zip(b_pos.iter()).enumerate() {
                    run_slice(slot, pos0, t, 1)?;
                }
            }
        }
        self.launch_linear(
            self.mamba_norm_out.ptr(),
            &mw.out_proj,
            self.sub_out.ptr(),
            n_toks,
            h,
            d_inner,
        )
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
            RocmLayerKv::None | RocmLayerKv::Mamba2State { .. } => {
                unreachable!("GQA layer must have KV cache")
            }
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
            if let Some(ref df) = self.dflash {
                df.capture_tap_2d(&self.rt, global_l, self.residual.ptr(), h, 1)?;
            }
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
                // SAFETY: Matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16` (16x32x128 split-warp tile).
                unsafe {
                    a.launch(
                        &self.rt,
                        nv.gemm_nvfp4_gate_up_swiglu,
                        [(inter as u32).div_ceil(32), (n_toks as u32).div_ceil(16), 1],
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
                // SAFETY: Matches `laminar_moe_router_gemm_bf16_f32` (BlockIr: 1 wave32 per (expert, tok)).
                unsafe {
                    a.launch(
                        &self.rt,
                        rfn,
                        [num_experts as u32, n_toks as u32, 1],
                        [32, 1, 1],
                    )?;
                }
            }
            _ => bail!("RocmDecoderBackend MoE router currently expects BF16 router weight"),
        }

        // 2. Top-K routing
        match router {
            RouterKind::SigmoidBias { n_group, .. }
                if n_group <= 1 && (norm_topk_prob || top_k == 1) =>
            {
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
                    .u32(0)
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
                        [(moe_inter as u32).div_ceil(4), top_k as u32, n_toks as u32],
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
                        [(moe_inter as u32).div_ceil(4), top_k as u32, n_toks as u32],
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
                let (gx, gy) = if rows == 1 {
                    ((vocab as u32).div_ceil(4), 1u32)
                } else {
                    ((vocab as u32).div_ceil(64), (rows as u32).div_ceil(16))
                };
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
                // SAFETY: Matches `laminar_lm_head_nvfp4_f32` (4 rows/CTA GEMV for m==1, 64x64 WMMA for m>1).
                unsafe {
                    a.launch(&self.rt, nv.lm_head_nvfp4, [gx, gy, 1], [128, 1, 1])?;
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

        // Upload batched position & slot-offset metadata once for all layers.
        if let DecoderKvAddressing::BatchedSlots {
            positions,
            global_bases,
            ..
        } = kv_mode
        {
            for (i, (&p, &gb)) in positions.iter().zip(global_bases.iter()).enumerate() {
                self.host_pos_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(p as u32).to_le_bytes());
                self.host_off_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(gb as u32).to_le_bytes());
            }
            let b_bytes = n_toks * 4;
            self.rt
                .copy_htod_async(self.batch_pos_ids.ptr(), &self.host_pos_bytes[..b_bytes])?;
            self.rt.copy_htod_async(
                self.batch_slot_offsets.ptr(),
                &self.host_off_bytes[..b_bytes],
            )?;
        }

        let mut pre_normed_ready = false;
        for local_l in 0..self.layers.len() {
            let global_l = self.stage.start_layer + local_l;
            if let Some(ref df) = self.dflash {
                df.capture_tap_2d(&self.rt, global_l, self.residual.ptr(), h, n_toks)?;
            }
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
                match (&lspec.mixer, &self.layers[local_l].mixer) {
                    (MixerSpec::GqaAttn { .. }, GenericMixerWeights::GqaAttn(attn)) => {
                        let g = AttnGeom::from_mixer(&lspec.mixer);
                        self.launch_qkv_projections(attn, g, n_toks)?;
                        self.run_layer_gqa_attention(local_l, g, n_toks, kv_mode)?;
                        self.launch_linear(
                            self.attn_out.ptr(),
                            &attn.o_proj,
                            self.sub_out.ptr(),
                            n_toks,
                            h,
                            g.n_q * g.head_dim,
                        )?;
                    }
                    (
                        MixerSpec::Mamba2 {
                            num_heads,
                            head_dim,
                            ssm_state_size,
                            n_groups,
                            conv_kernel,
                            norm_group_size,
                            time_step_limit,
                            ..
                        },
                        GenericMixerWeights::Mamba2(mw),
                    ) => {
                        self.run_layer_mamba2(
                            local_l,
                            mw,
                            *num_heads,
                            *head_dim,
                            *ssm_state_size,
                            *n_groups,
                            *conv_kernel,
                            *norm_group_size,
                            *time_step_limit,
                            n_toks,
                            kv_mode,
                        )?;
                    }
                    _ => bail!("RocmDecoderBackend unsupported mixer spec/weight combination"),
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

    fn dflash_spec(&self) -> Option<Dflash2Spec> {
        self.dflash.as_ref().map(Dflash2RocmState::spec)
    }

    fn set_dflash_ctx_len(&mut self, slot: usize, ctx_len: usize) {
        if let Some(ref mut df) = self.dflash {
            df.set_ctx_len(slot, ctx_len);
        }
    }

    fn commit_dflash_context(&mut self, slot: usize, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(ref mut df) = self.dflash else {
            return Ok(());
        };
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 ROCm kernels missing")?;
        if let Some((b_pos0, b_rows)) = df.take_backlog(slot) {
            df.commit_context(
                &self.rt,
                &self.kernels,
                df_kernels,
                self.sub_out.ptr(),
                self.normed.ptr(),
                self.q_buf.ptr(),
                self.gate_buf.ptr(),
                true,
                slot,
                b_pos0,
                b_rows,
            )?;
        }
        df.commit_context(
            &self.rt,
            &self.kernels,
            df_kernels,
            self.sub_out.ptr(),
            self.normed.ptr(),
            self.q_buf.ptr(),
            self.gate_buf.ptr(),
            false,
            slot,
            pos0,
            n_toks,
        )
    }

    fn stash_dflash_taps(&mut self, slots: &[usize], positions: &[usize]) -> Result<()> {
        let Some(ref mut df) = self.dflash else {
            return Ok(());
        };
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 ROCm kernels missing")?;
        for (row, (&slot, &pos)) in slots.iter().zip(positions.iter()).enumerate() {
            if df.must_flush_before(slot, pos)
                && let Some((b_pos0, b_rows)) = df.take_backlog(slot)
            {
                df.commit_context(
                    &self.rt,
                    &self.kernels,
                    df_kernels,
                    self.sub_out.ptr(),
                    self.normed.ptr(),
                    self.q_buf.ptr(),
                    self.gate_buf.ptr(),
                    true,
                    slot,
                    b_pos0,
                    b_rows,
                )?;
            }
            df.stash_tap_row(&self.rt, row, slot, pos)?;
        }
        Ok(())
    }

    fn draft_dflash_block(
        &mut self,
        slot: usize,
        anchor: u32,
        temp: f32,
        rng: &mut u64,
    ) -> Result<Dflash2DraftStep> {
        let Some(ref mut df) = self.dflash else {
            bail!("draft_dflash_block called without attached DFlash-2 drafter");
        };
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 ROCm kernels missing")?;
        if let Some((b_pos0, b_rows)) = df.take_backlog(slot) {
            df.commit_context(
                &self.rt,
                &self.kernels,
                df_kernels,
                self.sub_out.ptr(),
                self.normed.ptr(),
                self.q_buf.ptr(),
                self.gate_buf.ptr(),
                true,
                slot,
                b_pos0,
                b_rows,
            )?;
        }
        let target_embed = self
            .embed_tokens
            .as_ref()
            .context("ROCm DFlash-2 requires stage-0 embed_tokens")?;
        let target_lm_head = self
            .lm_head
            .as_ref()
            .context("ROCm DFlash-2 requires lm_head")?;
        let ctx = DflashRocmCtx {
            rt: &self.rt,
            kernels: &self.kernels,
            df_kernels,
            target_spec: &self.spec,
            target_embed,
            target_lm_head,
            logits_f32_ptr: self.logits_f32.ptr(),
        };
        df.draft_block(&ctx, &mut self.host_embed_scratch, slot, anchor, temp, rng)
    }

    fn read_dflash_cand_ids(&self) -> Result<Vec<u32>> {
        let Some(ref df) = self.dflash else {
            return Ok(Vec::new());
        };
        df.read_cand_ids(&self.rt)
    }

    fn verify_dflash_stochastic(
        &mut self,
        draft: &Dflash2DraftStep,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2VerifyOutcome> {
        let Some(ref mut df) = self.dflash else {
            bail!("verify_dflash_stochastic called without attached DFlash-2 drafter");
        };
        let df_kernels = self
            .kernels
            .dflash
            .as_ref()
            .context("DFlash-2 ROCm kernels missing")?;
        df.verify_stochastic(
            &self.rt,
            df_kernels,
            self.logits_f32.ptr(),
            self.spec.vocab,
            draft,
            sampling,
            rng,
        )
    }

    fn dflash_snapshot_layer_bytes(&self) -> Vec<usize> {
        self.dflash
            .as_ref()
            .map_or_else(Vec::new, Dflash2RocmState::snapshot_layer_bytes)
    }

    fn mamba_snapshot_layout(&self, _slot: usize) -> Vec<(usize, usize)> {
        self.kv_caches
            .iter()
            .filter_map(|kv| match kv {
                RocmLayerKv::Mamba2State {
                    conv_slot_bytes,
                    ssm_slot_bytes,
                    ..
                } => Some((*conv_slot_bytes, *ssm_slot_bytes)),
                _ => None,
            })
            .collect()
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
        let mut swa_idx = 0usize;
        let mut mamba_idx = 0usize;
        for kv in &self.kv_caches {
            match kv {
                RocmLayerKv::SwaBf16(slots) => {
                    let (bk, bv) = &slots[slot];
                    self.rt
                        .copy_dtoh(&mut dst.swa_k[swa_idx][..bk.byte_len()], bk.ptr())?;
                    self.rt
                        .copy_dtoh(&mut dst.swa_v[swa_idx][..bv.byte_len()], bv.ptr())?;
                    swa_idx += 1;
                }
                RocmLayerKv::Mamba2State {
                    slots,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } => {
                    let (bc, bs) = &slots[slot];
                    self.rt
                        .copy_dtoh(&mut dst.mamba_conv[mamba_idx][..*conv_slot_bytes], bc.ptr())?;
                    self.rt
                        .copy_dtoh(&mut dst.mamba_ssm[mamba_idx][..*ssm_slot_bytes], bs.ptr())?;
                    mamba_idx += 1;
                }
                _ => {}
            }
        }
        if let Some(ref df) = self.dflash {
            df.copy_snapshot_to_host(&self.rt, slot, dst)?;
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        src: &SwaPrefixSnapshot,
    ) -> Result<()> {
        self.rt.sync()?;
        let mut swa_idx = 0usize;
        let mut mamba_idx = 0usize;
        for kv in &self.kv_caches {
            match kv {
                RocmLayerKv::SwaBf16(slots) => {
                    let (bk, bv) = &slots[slot];
                    self.rt
                        .copy_htod(bk.ptr(), &src.swa_k[swa_idx][..bk.byte_len()])?;
                    self.rt
                        .copy_htod(bv.ptr(), &src.swa_v[swa_idx][..bv.byte_len()])?;
                    swa_idx += 1;
                }
                RocmLayerKv::Mamba2State {
                    slots,
                    conv_slot_bytes,
                    ssm_slot_bytes,
                } => {
                    let (bc, bs) = &slots[slot];
                    self.rt
                        .copy_htod(bc.ptr(), &src.mamba_conv[mamba_idx][..*conv_slot_bytes])?;
                    self.rt
                        .copy_htod(bs.ptr(), &src.mamba_ssm[mamba_idx][..*ssm_slot_bytes])?;
                    mamba_idx += 1;
                }
                _ => {}
            }
        }
        if let Some(ref mut df) = self.dflash {
            df.restore_snapshot_from_host(&self.rt, slot, src)?;
        }
        Ok(())
    }
}

// ============================================================================
// Shared Low-Level Kernel Launch Helpers (reused by `dflash_rocm.rs`)
// ============================================================================

#[expect(clippy::too_many_arguments, reason = "RMSNorm HIP kernel ABI")]
pub(super) fn launch_rmsnorm_fn(
    rt: &RocmRuntime,
    func: HipFunction,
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
    // SAFETY: Matches `laminar_rmsnorm_bf16`.
    unsafe { a.launch(rt, func, [rows as u32, 1, 1], [256, 1, 1]) }
}

pub(super) fn launch_add_inplace_fn(
    rt: &RocmRuntime,
    func: HipFunction,
    a_ptr: HipDevicePtr,
    b_ptr: HipDevicePtr,
    n_elems: usize,
) -> Result<()> {
    let n = n_elems as u32;
    let mut a = HipArgs::default();
    a.ptr(a_ptr).ptr(b_ptr).u32(n);
    // SAFETY: Matches `laminar_add_inplace_bf16`.
    unsafe { a.launch(rt, func, [n.div_ceil(256), 1, 1], [256, 1, 1]) }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "dense BF16 WMMA GEMM ABI"
)]
pub(super) fn launch_bf16_gemm_fn(
    rt: &RocmRuntime,
    func: HipFunction,
    x: HipDevicePtr,
    w: HipDevicePtr,
    y: HipDevicePtr,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let mut a = HipArgs::default();
    a.ptr(x)
        .ptr(w)
        .ptr(y)
        .u32(m as u32)
        .u32(n as u32)
        .u32(k as u32);
    // SAFETY: Matches `laminar_gemm_bf16`.
    unsafe {
        a.launch(
            rt,
            func,
            [(n as u32).div_ceil(64), (m as u32).div_ceil(64), 1],
            [128, 1, 1],
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "small-N BF16 GEMM ABI"
)]
pub(super) fn launch_bf16_gemm_small_n_fn(
    rt: &RocmRuntime,
    func: HipFunction,
    x: HipDevicePtr,
    w: HipDevicePtr,
    y: HipDevicePtr,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let mut a = HipArgs::default();
    a.ptr(x)
        .ptr(w)
        .ptr(y)
        .u32(m as u32)
        .u32(n as u32)
        .u32(k as u32);
    // SAFETY: Matches `laminar_gemm_bf16_small_n` (BlockIr BM=2, BN=4, 256-thread K-reduce).
    unsafe {
        a.launch(
            rt,
            func,
            [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
            [256, 1, 1],
        )
    }
}

#[expect(clippy::many_single_char_names, reason = "standard GEMM notation")]
pub(super) fn launch_nvfp4_linear_fn(
    rt: &RocmRuntime,
    nv: &Nvfp4RocmKernels,
    x: HipDevicePtr,
    w: &Nvfp4Linear<RocmBuffer>,
    y: HipDevicePtr,
    m: usize,
) -> Result<()> {
    let n = w.out_dim;
    let k = w.in_dim;
    let mut a = HipArgs::default();
    if m == 1 {
        a.ptr(x)
            .ptr(w.w_u8.ptr())
            .ptr(w.sc_u8.ptr())
            .ptr(y)
            .f32(w.gs2)
            .u32(n as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_gemv_nvfp4_bf16`.
        unsafe {
            a.launch(
                rt,
                nv.gemv_nvfp4,
                [(n as u32).div_ceil(4), 1, 1],
                [128, 1, 1],
            )
        }
    } else if m >= 64 {
        a.ptr(x)
            .ptr(w.w_u8.ptr())
            .ptr(w.sc_u8.ptr())
            .ptr(y)
            .f32(w.gs2)
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_gemm_nvfp4_prefill_bf16`.
        unsafe {
            a.launch(
                rt,
                nv.gemm_nvfp4_prefill,
                [(n as u32).div_ceil(128), (m as u32).div_ceil(128), 1],
                [256, 1, 1],
            )
        }
    } else {
        a.ptr(x)
            .ptr(w.w_u8.ptr())
            .ptr(w.sc_u8.ptr())
            .ptr(y)
            .f32(w.gs2)
            .u32(m as u32)
            .u32(n as u32)
            .u32(k as u32);
        // SAFETY: Matches `laminar_gemm_nvfp4_bf16` (16x64x128 BF16 WMMA).
        unsafe {
            a.launch(
                rt,
                nv.gemm_nvfp4,
                [(n as u32).div_ceil(64), (m as u32).div_ceil(16), 1],
                [128, 1, 1],
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused 3-way Q/K/V NVFP4 WMMA kernel ABI"
)]
pub(super) fn launch_nvfp4_qkv_fn(
    rt: &RocmRuntime,
    nv: &Nvfp4RocmKernels,
    x: HipDevicePtr,
    wq: &Nvfp4Linear<RocmBuffer>,
    wk: &Nvfp4Linear<RocmBuffer>,
    wv: &Nvfp4Linear<RocmBuffer>,
    yq: HipDevicePtr,
    yk: HipDevicePtr,
    yv: HipDevicePtr,
    m: usize,
) -> Result<()> {
    let q_w = wq.out_dim as u32;
    let kv_w = wk.out_dim as u32;
    let gx = q_w.div_ceil(64) + kv_w.div_ceil(64) * 2;
    let gy = (m as u32).div_ceil(16);
    let mut a = HipArgs::default();
    a.ptr(x)
        .ptr(wq.w_u8.ptr())
        .ptr(wq.sc_u8.ptr())
        .ptr(wk.w_u8.ptr())
        .ptr(wk.sc_u8.ptr())
        .ptr(wv.w_u8.ptr())
        .ptr(wv.sc_u8.ptr())
        .ptr(wq.w_u8.ptr())
        .ptr(wq.sc_u8.ptr())
        .ptr(yq)
        .ptr(yk)
        .ptr(yv)
        .ptr(yq)
        .f32(wq.gs2)
        .f32(wk.gs2)
        .f32(wv.gs2)
        .f32(wq.gs2)
        .u32(m as u32)
        .u32(q_w)
        .u32(kv_w)
        .u32(wq.in_dim as u32);
    // SAFETY: Matches `laminar_gemm_nvfp4_qkvg_bf16`; grid.x covers only [0..blk_q + 2*blk_kv).
    unsafe { a.launch(rt, nv.gemm_nvfp4_qkvg, [gx, gy, 1], [128, 1, 1]) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard GEMM/SwiGLU tensor dimension names (x, y, m, h)"
)]
pub(super) fn launch_nvfp4_gate_up_swiglu_fn(
    rt: &RocmRuntime,
    nv: &Nvfp4RocmKernels,
    x: HipDevicePtr,
    wg: &Nvfp4Linear<RocmBuffer>,
    wu: &Nvfp4Linear<RocmBuffer>,
    y: HipDevicePtr,
    m: usize,
) -> Result<()> {
    let inter = wg.out_dim as u32;
    let h = wg.in_dim as u32;
    let mut a = HipArgs::default();
    if m == 1 {
        a.ptr(x)
            .ptr(wg.w_u8.ptr())
            .ptr(wg.sc_u8.ptr())
            .ptr(wu.w_u8.ptr())
            .ptr(wu.sc_u8.ptr())
            .ptr(y)
            .f32(wg.gs2)
            .f32(wu.gs2)
            .u32(inter)
            .u32(h);
        // SAFETY: Matches `laminar_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                rt,
                nv.gemv_nvfp4_gate_up_swiglu,
                [inter.div_ceil(4), 1, 1],
                [128, 1, 1],
            )
        }
    } else {
        a.ptr(x)
            .ptr(wg.w_u8.ptr())
            .ptr(wg.sc_u8.ptr())
            .ptr(wu.w_u8.ptr())
            .ptr(wu.sc_u8.ptr())
            .ptr(y)
            .f32(wg.gs2)
            .f32(wu.gs2)
            .u32(m as u32)
            .u32(inter)
            .u32(h);
        // SAFETY: Matches `laminar_gemm_nvfp4_gate_up_swiglu_bf16` (16x32x128 split-warp).
        unsafe {
            a.launch(
                rt,
                nv.gemm_nvfp4_gate_up_swiglu,
                [inter.div_ceil(32), (m as u32).div_ceil(16), 1],
                [128, 1, 1],
            )
        }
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
        // 3. Continuous batching (B=2 GPU batched decode) parity on both Qwen3 BF16 & Muse Glimmer NVFP4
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
