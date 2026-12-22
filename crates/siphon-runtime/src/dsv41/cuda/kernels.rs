//! Canonical Laminar CUDA kernel bindings, JIT compilation, and core launchers.

use super::glue::Dsv41CudaGlueKernels;
use super::lcfg;
use super::weights::{GpuHeadWeight, GpuLinearWeight};
use crate::dsv41::{Dsv41ExpertWeight, Dsv41ScoringFunc};
use crate::gpu::{Gpu, GpuArchCaps, KernelArgs, load_module};
use crate::jit::{ENV_JIT_DIR, JitRegistry, kernel_bundle_dir};
use crate::ops::cublaslt::CublasLt;
use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _,
};
use cudarc::nvrtc::Ptx;
use siphon_kernels::jit::compile_cuda_source_to_cubin;
use siphon_kernels::{CanonicalBundleSpec, KernelJitCache};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// 2. Canonical Laminar CUDA Kernel Bindings
// ---------------------------------------------------------------------------

/// Pre-allocated GPU scratch buffers for unique-expert CSR grouping + hoisted FWHT (`M > 1`).
pub(super) struct GpuMoeCsrScratch {
    pub(super) unique_expert_ids: CudaSlice<u32>,
    pub(super) csr_offsets: CudaSlice<u32>,
    pub(super) sorted_tok_slot: CudaSlice<u32>,
    pub(super) num_unique_out: CudaSlice<u32>,
    pub(super) x_rot_bf16: CudaSlice<u16>,
    pub(super) eh_rot_bf16: CudaSlice<u16>,
}

impl GpuMoeCsrScratch {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cap_seq: usize,
        max_topk: usize,
        d: usize,
        inter: usize,
    ) -> Result<Self> {
        let cap_slots = (cap_seq * max_topk).max(1);
        Ok(Self {
            unique_expert_ids: stream.alloc_zeros::<u32>(cap_slots)?,
            csr_offsets: stream.alloc_zeros::<u32>(cap_slots + 1)?,
            sorted_tok_slot: stream.alloc_zeros::<u32>(cap_slots)?,
            num_unique_out: stream.alloc_zeros::<u32>(1)?,
            x_rot_bf16: stream.alloc_zeros::<u16>((cap_seq * d).max(1))?,
            eh_rot_bf16: stream.alloc_zeros::<u16>((cap_slots * inter).max(1))?,
        })
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.unique_expert_ids.len()
            + self.csr_offsets.len()
            + self.sorted_tok_slot.len()
            + self.num_unique_out.len())
            * size_of::<u32>()
            + (self.x_rot_bf16.len() + self.eh_rot_bf16.len()) * size_of::<u16>()) as u64
    }
}

/// Lazily initialized Tensor Core prefill GEMM scratch (`CublasLt` + BF16 dequant buffer for
/// block-32x32 FP8 weights when `m >= 32`). Zero VRAM is allocated during decode-only runs.
struct PrefillGemmScratch {
    cublaslt_tried: bool,
    cublaslt: Option<CublasLt>,
    dequant_bf16: Option<CudaSlice<u16>>,
}

// SAFETY: `PrefillGemmScratch` is accessed exclusively through `Dsv41CudaKernels::prefill_gemm`
// (`Mutex`), guaranteeing single-threaded access to `CublasLt`'s handle and internal caches.
unsafe impl Send for PrefillGemmScratch {}

impl PrefillGemmScratch {
    const fn new() -> Self {
        Self {
            cublaslt_tried: false,
            cublaslt: None,
            dequant_bf16: None,
        }
    }

    fn ensure_cublaslt(&mut self, ctx: &Arc<CudaContext>) -> Option<&CublasLt> {
        if !self.cublaslt_tried {
            self.cublaslt_tried = true;
            let default_stream = ctx.default_stream();
            self.cublaslt = CublasLt::new(&default_stream).ok();
        }
        self.cublaslt.as_ref()
    }

    fn ensure_dequant_bf16(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        elems: usize,
    ) -> Result<u64> {
        let need_alloc = self
            .dequant_bf16
            .as_ref()
            .is_none_or(|buf| buf.len() < elems);
        if need_alloc {
            let cap = elems.max(1);
            let alloc_stream = ctx.default_stream();
            let buf = alloc_stream
                .alloc_zeros::<u16>(cap)
                .context("allocating FP8->BF16 prefill dequant scratch")?;
            alloc_stream
                .synchronize()
                .context("syncing FP8->BF16 prefill dequant scratch allocation")?;
            self.dequant_bf16 = Some(buf);
        }
        Ok(self
            .dequant_bf16
            .as_ref()
            .expect("dequant_bf16 allocated")
            .device_ptr(stream)
            .0)
    }
}

/// Loaded canonical Laminar `laminar_*` CUDA functions for DeepSeek-V4.1-Flash.
pub struct Dsv41CudaKernels {
    pub rmsnorm_bf16: CudaFunction,
    pub gemm_bf16: CudaFunction,
    pub gemm_bf16_small_n: CudaFunction,
    pub gemm_fp8_b32_ue8m0_bf16: CudaFunction,
    pub gemv_nvfp4_bf16: Option<CudaFunction>,
    pub gemm_nvfp4_bf16: Option<CudaFunction>,
    pub gemm_nvfp4_prefill_bf16: Option<CudaFunction>,
    pub gemv_int8_rowwise_f32: CudaFunction,
    pub add_inplace_bf16: CudaFunction,
    pub swiglu_bf16: CudaFunction,
    pub argmax_f32: CudaFunction,
    pub topk_f32_i32: CudaFunction,
    pub quant_pack_nvfp4_b16_bf16: CudaFunction,
    pub mhc_sinkhorn_f32: CudaFunction,
    pub mhc_pre_bf16: CudaFunction,
    pub mhc_pre_rmsnorm_bf16: Option<CudaFunction>,
    pub mhc_post_bf16: CudaFunction,
    pub gated_stream_inject_bf16: CudaFunction,
    pub rope_interleaved_partial_bf16: CudaFunction,
    pub sparse_kv_attn_sink_bf16: CudaFunction,
    pub sparse_kv_attn_sink_nvfp4: CudaFunction,
    pub indexer_score_bf16: CudaFunction,
    pub moe_router_group_topk: CudaFunction,
    pub moe_csr_group_u32: Option<CudaFunction>,
    pub clipped_swiglu_bf16: CudaFunction,
    pub fwht256_bf16_to_f32: Option<CudaFunction>,
    pub fwht256_bf16: Option<CudaFunction>,
    pub moe_absvq4d256_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4d256_w2_combine: Option<CudaFunction>,
    pub moe_absvq4d256_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq4d256_w2_combine_csr: Option<CudaFunction>,
    pub moe_absvq4096_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4096_w2_combine: Option<CudaFunction>,
    pub moe_absvq4096_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq4096_w2_combine_csr: Option<CudaFunction>,
    pub moe_absvq8d256_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq8d256_w2_combine: Option<CudaFunction>,
    pub moe_absvq8d256_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq8d256_w2_combine_csr: Option<CudaFunction>,
    pub moe_absvq8d16_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq8d16_w2_combine: Option<CudaFunction>,
    pub moe_absvq8d16_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_absvq8d16_w2_combine_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k3_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k3_w2_combine_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k4_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k4_w2_combine_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k5_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k5_w2_combine_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k6_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k6_w2_combine_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k7_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_qtip_v2_k7_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k2_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k2_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k3_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k3_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k4_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k4_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k5_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k5_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k6_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k6_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k7_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k7_w2_combine_csr: Option<CudaFunction>,
    pub moe_t16_k8_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_t16_k8_w2_combine_csr: Option<CudaFunction>,
    pub moe_mxfp4_gate_up_swiglu: Option<CudaFunction>,
    pub moe_mxfp4_w2_combine: Option<CudaFunction>,
    pub moe_mxfp4_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_mxfp4_w2_combine_csr: Option<CudaFunction>,
    pub moe_nvfp4_pe_gate_up_swiglu: Option<CudaFunction>,
    pub moe_nvfp4_pe_w2_combine: Option<CudaFunction>,
    pub moe_nvfp4_pe_gate_up_swiglu_csr: Option<CudaFunction>,
    pub moe_nvfp4_pe_w2_combine_csr: Option<CudaFunction>,
    pub moe_bf16_gate_up_swiglu: Option<CudaFunction>,
    pub moe_bf16_down_combine: Option<CudaFunction>,
    pub(super) glue: Arc<Dsv41CudaGlueKernels>,
    ctx: Arc<CudaContext>,
    prefill_gemm: Mutex<PrefillGemmScratch>,
    pub(super) _module: Arc<CudaModule>,
    _override_modules: Vec<Arc<CudaModule>>,
}

fn load_canonical_module_from_cache(
    ctx: &Arc<CudaContext>,
    cache: &KernelJitCache,
    arch_caps: &GpuArchCaps,
    bundle_spec: &CanonicalBundleSpec,
) -> Result<Arc<CudaModule>> {
    let target = arch_caps.to_engine_target();
    let stem = "laminar_dsv41";
    let artifact = cache
        .compile_canonical_cuda_bundle(&target, stem, bundle_spec)
        .context("compiling canonical DeepSeek-V4.1 CUDA kernel bundle")?;
    let cubin_bytes = std::fs::read(&artifact.artifact_path).with_context(|| {
        format!(
            "reading compiled canonical cubin {}",
            artifact.artifact_path.display()
        )
    })?;
    load_module(ctx, stem, &cubin_bytes)
}

impl Dsv41CudaKernels {
    /// Compiles (or hits disk cache for) the exact minimal canonical CUDA bundle for
    /// `bundle_spec` via [`KernelJitCache`] (or `SIPHON_JIT_DIR` / `--kernels` if set) and binds
    /// all `laminar_*` entry points.
    pub fn compile_and_load(gpu: &Gpu, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        Self::compile_and_load_with_dir(gpu.context(), &gpu.arch_caps(), bundle_spec, None, None)
    }

    /// Loads or hot-reloads canonical Laminar `laminar_*` kernels via `cuModuleLoadData`.
    ///
    /// - When `jit_dir` is `Some(path)`: supports a direct `.cubin`/`.ptx`/`.cu` file, a flat
    ///   override directory (`manifest.json`, `laminar_dsv41.{cubin,ptx,cu}`, and/or per-function
    ///   `<laminar_fn>.{cubin,ptx,cu}` overrides), or a `KernelJitCache` root directory.
    /// - When `jit_dir` is `None`: honors `--kernels` / `SIPHON_JIT_DIR` if set, otherwise reads
    ///   fresh from [`KernelJitCache::default_root()`] (picking up updated `.cubin` files on disk!).
    /// - Reuses `reuse_glue` whenever no `dsv41_glue` override is present so hot-reload avoids
    ///   recompiling glue PTX (`< 15 ms` total reload!).
    pub(super) fn compile_and_load_with_dir(
        ctx: &Arc<CudaContext>,
        arch_caps: &GpuArchCaps,
        bundle_spec: &CanonicalBundleSpec,
        jit_dir: Option<&Path>,
        reuse_glue: Option<&Arc<Dsv41CudaGlueKernels>>,
    ) -> Result<Self> {
        let stem = "laminar_dsv41";
        let target = arch_caps.to_engine_target();
        let effective_dir: Option<PathBuf> = jit_dir
            .map(Path::to_path_buf)
            .or_else(kernel_bundle_dir)
            .or_else(|| {
                std::env::var(ENV_JIT_DIR)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
            });

        let (module, registry) = if let Some(ref path) = effective_dir {
            if path.is_file() {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or_default();
                let loaded = if ext.eq_ignore_ascii_case("cubin") {
                    let bytes = std::fs::read(path)
                        .with_context(|| format!("reading hot-reload cubin {}", path.display()))?;
                    load_module(ctx, stem, &bytes)?
                } else if ext.eq_ignore_ascii_case("ptx") {
                    let text = std::fs::read_to_string(path)
                        .with_context(|| format!("reading hot-reload PTX {}", path.display()))?;
                    ctx.load_module(Ptx::from_src(text))
                        .with_context(|| format!("loading hot-reload PTX {}", path.display()))?
                } else if ext.eq_ignore_ascii_case("cu") {
                    let cubin = compile_cuda_source_to_cubin(path, &target)?;
                    load_module(ctx, stem, &cubin)?
                } else {
                    bail!(
                        "unsupported hot-reload kernel file {} (expected .cubin, .ptx, or .cu)",
                        path.display()
                    );
                };
                (loaded, None)
            } else {
                ensure!(
                    path.is_dir(),
                    "hot-reload kernel directory {} does not exist or is not a directory",
                    path.display()
                );
                let reg = JitRegistry::from_dir(path, &arch_caps.arch_name(), Vec::new())?;
                let loaded = if let Some(m) = reg.load_module_override(ctx, stem)? {
                    m
                } else if path.join(format!("{stem}.cu")).is_file() {
                    let cu_path = path.join(format!("{stem}.cu"));
                    let cubin = compile_cuda_source_to_cubin(&cu_path, &target)?;
                    load_module(ctx, stem, &cubin)?
                } else if path.join(target.cache_key()).is_dir() {
                    let custom_cache = KernelJitCache::new(path);
                    load_canonical_module_from_cache(ctx, &custom_cache, arch_caps, bundle_spec)?
                } else {
                    let default_cache = KernelJitCache::default_root();
                    load_canonical_module_from_cache(ctx, &default_cache, arch_caps, bundle_spec)?
                };
                (loaded, Some(reg))
            }
        } else {
            let cache = KernelJitCache::default_root();
            let loaded = load_canonical_module_from_cache(ctx, &cache, arch_caps, bundle_spec)?;
            (loaded, None)
        };

        let glue = if let Some(ref reg) = registry
            && let Some(glue_mod) = reg.load_module_override(ctx, "dsv41_glue")?
        {
            Arc::new(Dsv41CudaGlueKernels::from_module(glue_mod)?)
        } else if let Some(existing) = reuse_glue {
            Arc::clone(existing)
        } else {
            Arc::new(Dsv41CudaGlueKernels::compile_and_load_on(ctx)?)
        };

        Self::load(ctx, module, registry.as_ref(), glue, bundle_spec)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "loads all canonical DeepSeek-V4.1 attention, dense, AbsVQ, QTIP, and T16 K2..K8 CSR kernels"
    )]
    pub(super) fn load(
        ctx: &Arc<CudaContext>,
        module: Arc<CudaModule>,
        registry: Option<&JitRegistry>,
        glue: Arc<Dsv41CudaGlueKernels>,
        bundle_spec: &CanonicalBundleSpec,
    ) -> Result<Self> {
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let req = |name: &str| -> Result<CudaFunction> {
            if let Some(reg) = registry
                && let Some(func) = reg.load_function_override(ctx, name)?
            {
                return Ok(func);
            }
            module
                .load_function(name)
                .with_context(|| format!("loading canonical CUDA kernel `{name}`"))
        };
        let opt = |name: &str| -> Result<Option<CudaFunction>> {
            if selected.contains(name) {
                Ok(Some(req(name)?))
            } else {
                Ok(None)
            }
        };
        let loaded = Self {
            rmsnorm_bf16: req("laminar_rmsnorm_bf16")?,
            gemm_bf16: req("laminar_gemm_bf16")?,
            gemm_bf16_small_n: req("laminar_gemm_bf16_small_n")?,
            gemm_fp8_b32_ue8m0_bf16: req("laminar_gemm_fp8_b32_ue8m0_bf16")?,
            gemv_nvfp4_bf16: opt("laminar_gemv_nvfp4_bf16")?,
            gemm_nvfp4_bf16: opt("laminar_gemm_nvfp4_bf16")?,
            gemm_nvfp4_prefill_bf16: opt("laminar_gemm_nvfp4_prefill_bf16")?,
            gemv_int8_rowwise_f32: req("laminar_gemv_int8_rowwise_f32")?,
            add_inplace_bf16: req("laminar_add_inplace_bf16")?,
            swiglu_bf16: req("laminar_swiglu_bf16")?,
            argmax_f32: req("laminar_argmax_f32")?,
            topk_f32_i32: req("laminar_topk_f32_i32")?,
            quant_pack_nvfp4_b16_bf16: req("laminar_quant_pack_nvfp4_b16_bf16")?,
            mhc_sinkhorn_f32: req("laminar_mhc_sinkhorn_f32")?,
            mhc_pre_bf16: req("laminar_mhc_pre_bf16")?,
            mhc_pre_rmsnorm_bf16: opt("laminar_mhc_pre_rmsnorm_bf16")?,
            mhc_post_bf16: req("laminar_mhc_post_bf16")?,
            gated_stream_inject_bf16: req("laminar_gated_stream_inject_bf16")?,
            rope_interleaved_partial_bf16: req("laminar_rope_interleaved_partial_bf16")?,
            sparse_kv_attn_sink_bf16: req("laminar_sparse_kv_attn_sink_bf16")?,
            sparse_kv_attn_sink_nvfp4: req("laminar_sparse_kv_attn_sink_nvfp4")?,
            indexer_score_bf16: req("laminar_indexer_score_bf16")?,
            moe_router_group_topk: req("laminar_moe_router_group_topk")?,
            moe_csr_group_u32: opt("laminar_moe_csr_group_u32")?,
            clipped_swiglu_bf16: req("laminar_clipped_swiglu_bf16")?,
            fwht256_bf16_to_f32: opt("laminar_fwht256_bf16_to_f32")?,
            fwht256_bf16: opt("laminar_fwht256_bf16")?,
            moe_absvq4d256_gate_up_swiglu: opt("laminar_moe_absvq4d256_gate_up_swiglu")?,
            moe_absvq4d256_w2_combine: opt("laminar_moe_absvq4d256_w2_combine")?,
            moe_absvq4d256_gate_up_swiglu_csr: opt("laminar_moe_absvq4d256_gate_up_swiglu_csr")?,
            moe_absvq4d256_w2_combine_csr: opt("laminar_moe_absvq4d256_w2_combine_csr")?,
            moe_absvq4096_gate_up_swiglu: opt("laminar_moe_absvq4096_gate_up_swiglu")?,
            moe_absvq4096_w2_combine: opt("laminar_moe_absvq4096_w2_combine")?,
            moe_absvq4096_gate_up_swiglu_csr: opt("laminar_moe_absvq4096_gate_up_swiglu_csr")?,
            moe_absvq4096_w2_combine_csr: opt("laminar_moe_absvq4096_w2_combine_csr")?,
            moe_absvq8d256_gate_up_swiglu: opt("laminar_moe_absvq8d256_gate_up_swiglu")?,
            moe_absvq8d256_w2_combine: opt("laminar_moe_absvq8d256_w2_combine")?,
            moe_absvq8d256_gate_up_swiglu_csr: opt("laminar_moe_absvq8d256_gate_up_swiglu_csr")?,
            moe_absvq8d256_w2_combine_csr: opt("laminar_moe_absvq8d256_w2_combine_csr")?,
            moe_absvq8d16_gate_up_swiglu: opt("laminar_moe_absvq8d16_gate_up_swiglu")?,
            moe_absvq8d16_w2_combine: opt("laminar_moe_absvq8d16_w2_combine")?,
            moe_absvq8d16_gate_up_swiglu_csr: opt("laminar_moe_absvq8d16_gate_up_swiglu_csr")?,
            moe_absvq8d16_w2_combine_csr: opt("laminar_moe_absvq8d16_w2_combine_csr")?,
            moe_qtip_v2_k3_gate_up_swiglu_csr: opt("laminar_moe_qtip_v2_k3_gate_up_swiglu_csr")?,
            moe_qtip_v2_k3_w2_combine_csr: opt("laminar_moe_qtip_v2_k3_w2_combine_csr")?,
            moe_qtip_v2_k4_gate_up_swiglu_csr: opt("laminar_moe_qtip_v2_k4_gate_up_swiglu_csr")?,
            moe_qtip_v2_k4_w2_combine_csr: opt("laminar_moe_qtip_v2_k4_w2_combine_csr")?,
            moe_qtip_v2_k5_gate_up_swiglu_csr: opt("laminar_moe_qtip_v2_k5_gate_up_swiglu_csr")?,
            moe_qtip_v2_k5_w2_combine_csr: opt("laminar_moe_qtip_v2_k5_w2_combine_csr")?,
            moe_qtip_v2_k6_gate_up_swiglu_csr: opt("laminar_moe_qtip_v2_k6_gate_up_swiglu_csr")?,
            moe_qtip_v2_k6_w2_combine_csr: opt("laminar_moe_qtip_v2_k6_w2_combine_csr")?,
            moe_qtip_v2_k7_gate_up_swiglu_csr: opt("laminar_moe_qtip_v2_k7_gate_up_swiglu_csr")?,
            moe_qtip_v2_k7_w2_combine_csr: opt("laminar_moe_qtip_v2_k7_w2_combine_csr")?,
            moe_t16_k2_gate_up_swiglu_csr: opt("laminar_moe_t16_k2_gate_up_swiglu_csr")?,
            moe_t16_k2_w2_combine_csr: opt("laminar_moe_t16_k2_w2_combine_csr")?,
            moe_t16_k3_gate_up_swiglu_csr: opt("laminar_moe_t16_k3_gate_up_swiglu_csr")?,
            moe_t16_k3_w2_combine_csr: opt("laminar_moe_t16_k3_w2_combine_csr")?,
            moe_t16_k4_gate_up_swiglu_csr: opt("laminar_moe_t16_k4_gate_up_swiglu_csr")?,
            moe_t16_k4_w2_combine_csr: opt("laminar_moe_t16_k4_w2_combine_csr")?,
            moe_t16_k5_gate_up_swiglu_csr: opt("laminar_moe_t16_k5_gate_up_swiglu_csr")?,
            moe_t16_k5_w2_combine_csr: opt("laminar_moe_t16_k5_w2_combine_csr")?,
            moe_t16_k6_gate_up_swiglu_csr: opt("laminar_moe_t16_k6_gate_up_swiglu_csr")?,
            moe_t16_k6_w2_combine_csr: opt("laminar_moe_t16_k6_w2_combine_csr")?,
            moe_t16_k7_gate_up_swiglu_csr: opt("laminar_moe_t16_k7_gate_up_swiglu_csr")?,
            moe_t16_k7_w2_combine_csr: opt("laminar_moe_t16_k7_w2_combine_csr")?,
            moe_t16_k8_gate_up_swiglu_csr: opt("laminar_moe_t16_k8_gate_up_swiglu_csr")?,
            moe_t16_k8_w2_combine_csr: opt("laminar_moe_t16_k8_w2_combine_csr")?,
            moe_mxfp4_gate_up_swiglu: opt("laminar_moe_mxfp4_gate_up_swiglu")?,
            moe_mxfp4_w2_combine: opt("laminar_moe_mxfp4_w2_combine")?,
            moe_mxfp4_gate_up_swiglu_csr: opt("laminar_moe_mxfp4_gate_up_swiglu_csr")?,
            moe_mxfp4_w2_combine_csr: opt("laminar_moe_mxfp4_w2_combine_csr")?,
            moe_nvfp4_pe_gate_up_swiglu: opt("laminar_moe_nvfp4_pe_gate_up_swiglu")?,
            moe_nvfp4_pe_w2_combine: opt("laminar_moe_nvfp4_pe_w2_combine")?,
            moe_nvfp4_pe_gate_up_swiglu_csr: opt("laminar_moe_nvfp4_pe_gate_up_swiglu_csr")?,
            moe_nvfp4_pe_w2_combine_csr: opt("laminar_moe_nvfp4_pe_w2_combine_csr")?,
            moe_bf16_gate_up_swiglu: opt("laminar_moe_bf16_gate_up_swiglu")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            glue,
            ctx: Arc::clone(ctx),
            prefill_gemm: Mutex::new(PrefillGemmScratch::new()),
            _module: module,
            _override_modules: registry.map_or_else(Vec::new, JitRegistry::cached_override_modules),
        };
        Ok(loaded)
    }

    pub(super) const fn supports_expert(&self, w: &Dsv41ExpertWeight) -> bool {
        match w {
            Dsv41ExpertWeight::Bf16 { .. } => {
                self.moe_bf16_gate_up_swiglu.is_some() && self.moe_bf16_down_combine.is_some()
            }
            Dsv41ExpertWeight::Mxfp4 { .. } => {
                self.moe_mxfp4_gate_up_swiglu.is_some() && self.moe_mxfp4_w2_combine.is_some()
            }
            Dsv41ExpertWeight::Nvfp4 { .. } => {
                self.moe_nvfp4_pe_gate_up_swiglu.is_some() && self.moe_nvfp4_pe_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq4d256 { .. } => {
                self.moe_absvq4d256_gate_up_swiglu.is_some()
                    && self.moe_absvq4d256_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq4096 { .. } => {
                self.moe_absvq4096_gate_up_swiglu.is_some()
                    && self.moe_absvq4096_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq8d256 { .. } => {
                self.moe_absvq8d256_gate_up_swiglu.is_some()
                    && self.moe_absvq8d256_w2_combine.is_some()
            }
            Dsv41ExpertWeight::AbsVq8d16 { .. } => {
                self.moe_absvq8d16_gate_up_swiglu.is_some()
                    && self.moe_absvq8d16_w2_combine.is_some()
            }
            Dsv41ExpertWeight::QtipV2K3 { .. } => {
                self.moe_qtip_v2_k3_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k3_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::QtipV2K4 { .. } => {
                self.moe_qtip_v2_k4_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k4_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::QtipV2K5 { .. } => {
                self.moe_qtip_v2_k5_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k5_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::QtipV2K6 { .. } => {
                self.moe_qtip_v2_k6_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k6_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::QtipV2K7 { .. } => {
                self.moe_qtip_v2_k7_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k7_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K2 { .. } => {
                self.moe_t16_k2_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k2_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K3 { .. } => {
                self.moe_t16_k3_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k3_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K4 { .. } => {
                self.moe_t16_k4_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k4_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K5 { .. } => {
                self.moe_t16_k5_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k5_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K6 { .. } => {
                self.moe_t16_k6_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k6_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K7 { .. } => {
                self.moe_t16_k7_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k7_w2_combine_csr.is_some()
            }
            Dsv41ExpertWeight::T16K8 { .. } => {
                self.moe_t16_k8_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k8_w2_combine_csr.is_some()
            }
        }
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "mirrors the 4 orthogonal MoE expert weight families"
    )]
    pub(super) const fn supports_moe_families(
        &self,
        has_bf16: bool,
        has_absvq: bool,
        has_mxfp4: bool,
        has_nvfp4_pe: bool,
    ) -> bool {
        (!has_bf16
            || (self.moe_bf16_gate_up_swiglu.is_some() && self.moe_bf16_down_combine.is_some()))
            && (!has_absvq
                || (self.moe_absvq4d256_gate_up_swiglu.is_some()
                    && self.moe_absvq4d256_w2_combine.is_some()
                    && self.moe_absvq4096_gate_up_swiglu.is_some()
                    && self.moe_absvq4096_w2_combine.is_some()
                    && self.moe_absvq8d256_gate_up_swiglu.is_some()
                    && self.moe_absvq8d256_w2_combine.is_some()
                    && self.moe_absvq8d16_gate_up_swiglu.is_some()
                    && self.moe_absvq8d16_w2_combine.is_some()
                    && self.moe_qtip_v2_k3_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k3_w2_combine_csr.is_some()
                    && self.moe_qtip_v2_k4_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k4_w2_combine_csr.is_some()
                    && self.moe_qtip_v2_k5_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k5_w2_combine_csr.is_some()
                    && self.moe_qtip_v2_k6_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k6_w2_combine_csr.is_some()
                    && self.moe_qtip_v2_k7_gate_up_swiglu_csr.is_some()
                    && self.moe_qtip_v2_k7_w2_combine_csr.is_some()
                    && self.moe_t16_k2_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k2_w2_combine_csr.is_some()
                    && self.moe_t16_k3_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k3_w2_combine_csr.is_some()
                    && self.moe_t16_k4_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k4_w2_combine_csr.is_some()
                    && self.moe_t16_k5_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k5_w2_combine_csr.is_some()
                    && self.moe_t16_k6_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k6_w2_combine_csr.is_some()
                    && self.moe_t16_k7_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k7_w2_combine_csr.is_some()
                    && self.moe_t16_k8_gate_up_swiglu_csr.is_some()
                    && self.moe_t16_k8_w2_combine_csr.is_some()))
            && (!has_mxfp4
                || (self.moe_mxfp4_gate_up_swiglu.is_some() && self.moe_mxfp4_w2_combine.is_some()))
            && (!has_nvfp4_pe
                || (self.moe_nvfp4_pe_gate_up_swiglu.is_some()
                    && self.moe_nvfp4_pe_w2_combine.is_some()))
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_rmsnorm(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        y_ptr: u64,
        eps: f32,
        dim: usize,
        rows: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(w_ptr)
            .arg(y_ptr)
            .arg(eps)
            .arg(dim as u32)
            .arg(rows as u32)
            .arg(0u32);
        // SAFETY: exact ABI match for `laminar_rmsnorm_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.rmsnorm_bf16,
                lcfg((rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches BF16, FP8-B32, and NVFP4 linear projections across M=1, small-M, and prefill tiles"
    )]
    pub(super) fn launch_linear(
        &self,
        stream: &CudaStream,
        w: &GpuLinearWeight,
        x_ptr: u64,
        y_ptr: u64,
        m: usize,
    ) -> Result<()> {
        match w {
            GpuLinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => {
                let w_ptr = data.device_ptr(stream).0;
                if m > 1 && *out_dim <= 64 {
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(w_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16_small_n`.
                    unsafe {
                        a.launch(
                            stream,
                            &self.gemm_bf16_small_n,
                            lcfg(
                                ((*out_dim as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                                (256, 1, 1),
                            ),
                        )
                    }
                } else if m >= 32 && *out_dim >= 64 && *in_dim >= 64 {
                    let mut pg = self.prefill_gemm.lock().expect("prefill_gemm lock");
                    if let Some(lt) = pg.ensure_cublaslt(&self.ctx) {
                        // SAFETY: caller guarantees valid BF16 device buffers for `(m, out_dim, in_dim)`.
                        unsafe {
                            return lt.gemm_bf16_raw_ptrs(
                                stream, w_ptr, x_ptr, y_ptr, m, *out_dim, *in_dim,
                            );
                        }
                    }
                    drop(pg);
                    let gx = (*out_dim as u32).div_ceil(16);
                    let gy = (m as u32).div_ceil(16);
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(w_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16`.
                    unsafe { a.launch(stream, &self.gemm_bf16, lcfg((gx, gy, 1), (128, 1, 1))) }
                } else {
                    let (gx, gy) = if m == 1 {
                        ((*out_dim as u32).div_ceil(4), 1)
                    } else {
                        ((*out_dim as u32).div_ceil(16), (m as u32).div_ceil(16))
                    };
                    let mut a = KernelArgs::default();
                    a.arg(x_ptr)
                        .arg(w_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16`.
                    unsafe { a.launch(stream, &self.gemm_bf16, lcfg((gx, gy, 1), (128, 1, 1))) }
                }
            }
            GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride,
            } => {
                // During prefill (`m >= 32`), `laminar_gemm_fp8_b32_ue8m0_bf16`'s 4x8 decode tile
                // re-reads weights `m / 8` times on scalar ALU. Dequantizing block-32x32 FP8 once
                // into reusable BF16 scratch + Tensor Core GEMM is 15-50x faster.
                if m >= 32 && in_dim.is_multiple_of(4) {
                    let mut pg = self.prefill_gemm.lock().expect("prefill_gemm lock");
                    let deq_ptr =
                        pg.ensure_dequant_bf16(&self.ctx, stream, (*out_dim) * (*in_dim))?;
                    let total_vecs = ((*out_dim) * (*in_dim / 4)) as u64;
                    let blocks = u32::try_from(total_vecs.div_ceil(256))
                        .context("FP8 dequant grid overflow")?;
                    let mut da = KernelArgs::default();
                    da.arg(weight.device_ptr(stream).0)
                        .arg(scale.device_ptr(stream).0)
                        .arg(deq_ptr)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32)
                        .arg(*s_stride as u32);
                    // SAFETY: exact ABI match for `dsv41_dequant_fp8_b32_ue8m0_to_bf16`.
                    unsafe {
                        da.launch(
                            stream,
                            &self.glue.dequant_fp8_b32_ue8m0_to_bf16,
                            lcfg((blocks, 1, 1), (256, 1, 1)),
                        )?;
                    }
                    if let Some(lt) = pg.ensure_cublaslt(&self.ctx) {
                        // SAFETY: `deq_ptr` holds `out_dim * in_dim` BF16 values on `stream`.
                        unsafe {
                            return lt.gemm_bf16_raw_ptrs(
                                stream, deq_ptr, x_ptr, y_ptr, m, *out_dim, *in_dim,
                            );
                        }
                    }
                    drop(pg);
                    let gx = (*out_dim as u32).div_ceil(16);
                    let gy = (m as u32).div_ceil(16);
                    let mut ga = KernelArgs::default();
                    ga.arg(x_ptr)
                        .arg(deq_ptr)
                        .arg(y_ptr)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_bf16`.
                    return unsafe {
                        ga.launch(stream, &self.gemm_bf16, lcfg((gx, gy, 1), (128, 1, 1)))
                    };
                }
                let mut a = KernelArgs::default();
                a.arg(x_ptr)
                    .arg(weight.device_ptr(stream).0)
                    .arg(scale.device_ptr(stream).0)
                    .arg(y_ptr)
                    .arg(m as u32)
                    .arg(*out_dim as u32)
                    .arg(*in_dim as u32)
                    .arg(*s_stride as u32);
                // SAFETY: exact ABI match for `laminar_gemm_fp8_b32_ue8m0_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.gemm_fp8_b32_ue8m0_bf16,
                        lcfg(
                            ((*out_dim as u32).div_ceil(4), (m as u32).div_ceil(8), 1),
                            (128, 1, 1),
                        ),
                    )
                }
            }
            GpuLinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim,
            } => {
                let mut a = KernelArgs::default();
                if m == 1 {
                    let func = self
                        .gemv_nvfp4_bf16
                        .as_ref()
                        .context("missing laminar_gemv_nvfp4_bf16 for dense NVFP4 weight")?;
                    a.arg(x_ptr)
                        .arg(weight.device_ptr(stream).0)
                        .arg(scale.device_ptr(stream).0)
                        .arg(y_ptr)
                        .arg(*gs2)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemv_nvfp4_bf16`.
                    unsafe {
                        a.launch(
                            stream,
                            func,
                            lcfg(((*out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
                        )
                    }
                } else if m >= 32 {
                    let func = self.gemm_nvfp4_prefill_bf16.as_ref().context(
                        "missing laminar_gemm_nvfp4_prefill_bf16 for dense NVFP4 weight",
                    )?;
                    a.arg(x_ptr)
                        .arg(weight.device_ptr(stream).0)
                        .arg(scale.device_ptr(stream).0)
                        .arg(y_ptr)
                        .arg(*gs2)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_nvfp4_prefill_bf16`.
                    unsafe {
                        a.launch(
                            stream,
                            func,
                            lcfg(
                                ((*out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                                (128, 1, 1),
                            ),
                        )
                    }
                } else {
                    let func = self
                        .gemm_nvfp4_bf16
                        .as_ref()
                        .context("missing laminar_gemm_nvfp4_bf16 for dense NVFP4 weight")?;
                    a.arg(x_ptr)
                        .arg(weight.device_ptr(stream).0)
                        .arg(scale.device_ptr(stream).0)
                        .arg(y_ptr)
                        .arg(*gs2)
                        .arg(m as u32)
                        .arg(*out_dim as u32)
                        .arg(*in_dim as u32);
                    // SAFETY: exact ABI match for `laminar_gemm_nvfp4_bf16`.
                    unsafe {
                        a.launch(
                            stream,
                            func,
                            lcfg(
                                ((*out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                                (128, 1, 1),
                            ),
                        )
                    }
                }
            }
        }
    }

    pub(super) fn launch_add_inplace(
        &self,
        stream: &CudaStream,
        a_ptr: u64,
        b_ptr: u64,
        n_elems: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(a_ptr).arg(b_ptr).arg(n_elems as u32);
        // SAFETY: exact ABI match for `laminar_add_inplace_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.add_inplace_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_swiglu(
        &self,
        stream: &CudaStream,
        gate_ptr: u64,
        up_ptr: u64,
        out_ptr: u64,
        n_elems: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(gate_ptr).arg(up_ptr).arg(out_ptr).arg(n_elems as u32);
        // SAFETY: exact ABI match for `laminar_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.swiglu_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_argmax_f32(
        &self,
        stream: &CudaStream,
        logits_f32_ptr: u64,
        out_ids_ptr: u64,
        rows: usize,
        vocab: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(logits_f32_ptr)
            .arg(out_ids_ptr)
            .arg(rows as u32)
            .arg(vocab as u32);
        // SAFETY: exact ABI match for `laminar_argmax_f32`.
        unsafe {
            a.launch(
                stream,
                &self.argmax_f32,
                lcfg((rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_topk_f32_i32(
        &self,
        stream: &CudaStream,
        scores_ptr: u64,
        topk_out_ptr: u64,
        n_rows: usize,
        len: usize,
        score_stride: usize,
        top_k: usize,
        index_offset: i32,
    ) -> Result<()> {
        if n_rows == 0 || top_k == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(scores_ptr)
            .arg(topk_out_ptr)
            .arg(n_rows as u32)
            .arg(len as u32)
            .arg(score_stride as u32)
            .arg(top_k as u32)
            .arg(index_offset);
        // SAFETY: exact ABI match for `laminar_topk_f32_i32`.
        unsafe {
            a.launch(
                stream,
                &self.topk_f32_i32,
                lcfg((n_rows as u32, 1, 1), (256, 1, 1)),
            )
        }
    }

    pub(super) fn launch_quant_pack_nvfp4_b16_bf16(
        &self,
        stream: &CudaStream,
        src_bf16_ptr: u64,
        dst_nibbles_ptr: u64,
        dst_scales_ptr: u64,
        n_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let mut a = KernelArgs::default();
        a.arg(src_bf16_ptr)
            .arg(dst_nibbles_ptr)
            .arg(dst_scales_ptr)
            .arg(n_rows as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_quant_pack_nvfp4_b16_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.quant_pack_nvfp4_b16_bf16,
                lcfg((n_rows as u32, 1, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_gemv_int8_rowwise_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_q_ptr: u64,
        w_scale_ptr: u64,
        y_f32_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(w_q_ptr)
            .arg(w_scale_ptr)
            .arg(y_f32_ptr)
            .arg(m as u32)
            .arg(n as u32)
            .arg(k as u32)
            .arg(1.0f32)
            .arg(0.0f32);
        // SAFETY: exact ABI match for `laminar_gemv_int8_rowwise_f32`.
        unsafe {
            a.launch(
                stream,
                &self.gemv_int8_rowwise_f32,
                lcfg(
                    ((n as u32).div_ceil(4), (m as u32).div_ceil(4), 1),
                    (128, 1, 1),
                ),
            )
        }
    }

    /// Launches `lm_head` producing FP32 logits directly in `logits_f32_ptr` (using
    /// `laminar_gemv_int8_rowwise_f32` for INT8 heads or BF16/FP8 GEMM + BF16->F32 cast).
    pub(super) fn launch_head_to_f32(
        &self,
        stream: &CudaStream,
        head: &GpuHeadWeight,
        x_ptr: u64,
        scratch_bf16_ptr: u64,
        logits_f32_ptr: u64,
        m: usize,
    ) -> Result<()> {
        match head {
            GpuHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => self.launch_gemv_int8_rowwise_f32(
                stream,
                x_ptr,
                weight.device_ptr(stream).0,
                scale.device_ptr(stream).0,
                logits_f32_ptr,
                m,
                *out_dim,
                *in_dim,
            ),
            GpuHeadWeight::Linear(lin) => {
                self.launch_linear(stream, lin, x_ptr, scratch_bf16_ptr, m)?;
                self.launch_bf16_to_f32_scale(
                    stream,
                    scratch_bf16_ptr,
                    logits_f32_ptr,
                    m * lin.out_dim(),
                    1.0,
                )
            }
        }
    }

    pub(super) fn launch_fwht256_bf16(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        let func = self
            .fwht256_bf16
            .as_ref()
            .context("missing laminar_fwht256_bf16")?;
        let mut a = KernelArgs::default();
        a.arg(src_ptr).arg(dst_ptr).arg(rows as u32).arg(k as u32);
        // SAFETY: exact ABI match for `laminar_fwht256_bf16`.
        unsafe {
            a.launch(
                stream,
                func,
                lcfg(((k / 256) as u32, rows as u32, 1), (32, 1, 1)),
            )
        }
    }

    pub(super) fn launch_moe_csr_group_u32(
        &self,
        stream: &CudaStream,
        topk_ids_ptr: u64,
        csr: &GpuMoeCsrScratch,
        total_slots: usize,
        num_experts: usize,
    ) -> Result<()> {
        let func = self
            .moe_csr_group_u32
            .as_ref()
            .context("missing laminar_moe_csr_group_u32")?;
        let mut a = KernelArgs::default();
        a.arg(topk_ids_ptr)
            .arg(csr.unique_expert_ids.device_ptr(stream).0)
            .arg(csr.csr_offsets.device_ptr(stream).0)
            .arg(csr.sorted_tok_slot.device_ptr(stream).0)
            .arg(csr.num_unique_out.device_ptr(stream).0)
            .arg(total_slots as u32)
            .arg(num_experts as u32);
        // SAFETY: exact ABI match for `laminar_moe_csr_group_u32`.
        unsafe { a.launch(stream, func, lcfg((1, 1, 1), (256, 1, 1))) }
    }

    pub(super) fn launch_clipped_swiglu(
        &self,
        stream: &CudaStream,
        gate_ptr: u64,
        up_ptr: u64,
        out_ptr: u64,
        n_elems: usize,
        limit: f32,
    ) -> Result<()> {
        let eff_limit = if limit > 0.0 { limit } else { 1.0e30 };
        let mut a = KernelArgs::default();
        a.arg(gate_ptr)
            .arg(up_ptr)
            .arg(out_ptr)
            .arg(n_elems as u32)
            .arg(1.0f32)
            .arg(eff_limit)
            .arg(0.0f32);
        // SAFETY: exact ABI match for `laminar_clipped_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.clipped_swiglu_bf16,
                lcfg(((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_mhc_sinkhorn(
        &self,
        stream: &CudaStream,
        mixes_f32: u64,
        scale_f32: u64,
        base_f32: u64,
        pre_f32: u64,
        post_f32: u64,
        comb_f32: u64,
        n_tokens: usize,
        num_streams: usize,
        sinkhorn_iters: usize,
        eps: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(mixes_f32)
            .arg(scale_f32)
            .arg(base_f32)
            .arg(pre_f32)
            .arg(post_f32)
            .arg(comb_f32)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(sinkhorn_iters as u32)
            .arg(eps);
        // SAFETY: exact ABI match for `laminar_mhc_sinkhorn_f32`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_sinkhorn_f32,
                lcfg((n_tokens as u32, 1, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_mhc_pre(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        pre_ptr: u64,
        y_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(pre_ptr)
            .arg(y_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_mhc_pre_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_pre_bf16,
                lcfg(
                    ((dim as u32).div_ceil(256), n_tokens as u32, 1),
                    (256, 1, 1),
                ),
            )
        }
    }

    /// Fused dynamic mHC stream pre-contraction + RMSNorm (`laminar_mhc_pre_rmsnorm_bf16`),
    /// returning the number of CUDA kernel launches enqueued (`1` when fused, `2` on fallback).
    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_mhc_pre_rmsnorm(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        pre_ptr: u64,
        norm_w_ptr: u64,
        scratch_collapsed_ptr: u64,
        y_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
    ) -> Result<usize> {
        if let Some(func) = self.mhc_pre_rmsnorm_bf16.as_ref() {
            let mut a = KernelArgs::default();
            a.arg(x_ptr)
                .arg(pre_ptr)
                .arg(norm_w_ptr)
                .arg(y_ptr)
                .arg(n_tokens as u32)
                .arg(num_streams as u32)
                .arg(dim as u32)
                .arg(eps);
            // SAFETY: exact ABI match for `laminar_mhc_pre_rmsnorm_bf16`.
            unsafe {
                a.launch(stream, func, lcfg((n_tokens as u32, 1, 1), (256, 1, 1)))?;
            }
            Ok(1)
        } else {
            self.launch_mhc_pre(
                stream,
                x_ptr,
                pre_ptr,
                scratch_collapsed_ptr,
                n_tokens,
                num_streams,
                dim,
            )?;
            self.launch_rmsnorm(
                stream,
                scratch_collapsed_ptr,
                norm_w_ptr,
                y_ptr,
                eps,
                dim,
                n_tokens,
            )?;
            Ok(2)
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_mhc_post(
        &self,
        stream: &CudaStream,
        residual_ptr: u64,
        branch_ptr: u64,
        post_ptr: u64,
        comb_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(residual_ptr)
            .arg(branch_ptr)
            .arg(post_ptr)
            .arg(comb_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32);
        // SAFETY: exact ABI match for `laminar_mhc_post_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.mhc_post_bf16,
                lcfg(
                    (
                        (dim as u32).div_ceil(256),
                        num_streams as u32,
                        n_tokens as u32,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_gated_stream_inject(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        key_ptr: u64,
        value_ptr: u64,
        qk_weight_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        eps: f32,
        clamp_min: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(h_ptr)
            .arg(key_ptr)
            .arg(value_ptr)
            .arg(qk_weight_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(num_streams as u32)
            .arg(dim as u32)
            .arg(eps)
            .arg(clamp_min);
        // SAFETY: exact ABI match for `laminar_gated_stream_inject_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.gated_stream_inject_bf16,
                lcfg((n_tokens as u32, num_streams as u32, 1), (256, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_rope_partial(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        pos_ids_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        inverse: bool,
    ) -> Result<()> {
        let rope_offset = head_dim - rope_dim;
        let mut a = KernelArgs::default();
        a.arg(x_ptr)
            .arg(cos_ptr)
            .arg(sin_ptr)
            .arg(pos_ids_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(rope_offset as u32)
            .arg(rope_dim as u32)
            .arg(u32::from(inverse));
        // SAFETY: exact ABI match for `laminar_rope_interleaved_partial_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.rope_interleaved_partial_bf16,
                lcfg((n_heads as u32, n_tokens as u32, 1), (64, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_indexer_score(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        k_ptr: u64,
        weights_ptr: u64,
        scores_out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(k_ptr)
            .arg(weights_ptr)
            .arg(scores_out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32);
        // SAFETY: exact ABI match for `laminar_indexer_score_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.indexer_score_bf16,
                lcfg((kv_len as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_sparse_kv_attn_sink(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        kv_ptr: u64,
        topk_idxs_ptr: u64,
        attn_sink_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(kv_ptr)
            .arg(topk_idxs_ptr)
            .arg(attn_sink_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32)
            .arg(max_k as u32)
            .arg(softmax_scale);
        // SAFETY: exact ABI match for `laminar_sparse_kv_attn_sink_bf16`.
        unsafe {
            a.launch(
                stream,
                &self.sparse_kv_attn_sink_bf16,
                lcfg((n_heads as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_sparse_kv_attn_sink_nvfp4(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        kv_nibbles_ptr: u64,
        kv_scales_ptr: u64,
        topk_idxs_ptr: u64,
        attn_sink_ptr: u64,
        out_ptr: u64,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        kv_len: usize,
        max_k: usize,
        softmax_scale: f32,
    ) -> Result<()> {
        let mut a = KernelArgs::default();
        a.arg(q_ptr)
            .arg(kv_nibbles_ptr)
            .arg(kv_scales_ptr)
            .arg(topk_idxs_ptr)
            .arg(attn_sink_ptr)
            .arg(out_ptr)
            .arg(n_tokens as u32)
            .arg(n_heads as u32)
            .arg(head_dim as u32)
            .arg(kv_len as u32)
            .arg(max_k as u32)
            .arg(softmax_scale);
        // SAFETY: exact ABI match for `laminar_sparse_kv_attn_sink_nvfp4`.
        unsafe {
            a.launch(
                stream,
                &self.sparse_kv_attn_sink_nvfp4,
                lcfg((n_heads as u32, n_tokens as u32, 1), (128, 1, 1)),
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    pub(super) fn launch_moe_router_group_topk(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        bias_ptr: u64,
        topk_ids_ptr: u64,
        topk_weights_ptr: u64,
        n_tokens: usize,
        num_experts: usize,
        top_k: usize,
        scoring: Dsv41ScoringFunc,
        renorm: bool,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        let scoring_mode: u32 = match scoring {
            Dsv41ScoringFunc::Softmax => 0,
            Dsv41ScoringFunc::Sigmoid => 1,
            Dsv41ScoringFunc::SqrtSoftplus => 2,
        };
        let mut a = KernelArgs::default();
        a.arg(logits_ptr)
            .arg(bias_ptr)
            .arg(topk_ids_ptr)
            .arg(topk_weights_ptr)
            .arg(n_tokens as u32)
            .arg(num_experts as u32)
            .arg(top_k as u32)
            .arg(1u32) // n_group = 1
            .arg(1u32) // topk_group = 1
            .arg(scoring_mode)
            .arg(1u32) // has_bias = 1
            .arg(u32::from(renorm))
            .arg(routed_scaling_factor);
        // SAFETY: exact ABI match for `laminar_moe_router_group_topk`.
        unsafe {
            a.launch(
                stream,
                &self.moe_router_group_topk,
                lcfg((n_tokens as u32, 1, 1), (256, 1, 1)),
            )
        }
    }
}
