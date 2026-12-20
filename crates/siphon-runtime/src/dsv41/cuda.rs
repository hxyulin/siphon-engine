//! Live NVIDIA CUDA GPU backend for DeepSeek-V4.1-Flash using 100% canonical Laminar
//! `laminar_*` kernels compiled on demand via [`KernelJitCache`] (zero handwritten `.cu` files).
//!
//! Features:
//! - Full backbone OR arbitrary pipeline-parallel stage ranges (`stage_start..stage_end`),
//!   passing `(h, pre_mix)` via [`Dsv41StageBoundary`] (compatible with CPU stages and TCP/RDMA
//!   stage transports).
//! - Zero-VRAM NVMe Engram offloading: triggers `EngramDiskStore::prefetch_hashes` at step start,
//!   uploads only the tiny `[seq_len, n_cols * engram_head_dim]` BF16 unpacked rows (`12 KiB/tok`),
//!   and runs `laminar_gemm_fp8_b32_ue8m0_bf16` + `laminar_gated_stream_inject_bf16` on GPU.
//! - All 5 routed MoE expert formats on GPU: `BF16`, `NVFP4-PE`, `MXFP4`, `AbsVQ-4D-256`, and
//!   `AbsVQ-8D-4096` (with universal 1 KiB & 32 KiB codebooks uploaded once).
//! - Unified GPU speculative decoding session ([`Dsv41CudaSpecSession`]) supporting Built-in
//!   DSpark, DFly-2, DFlash-2, Prompt Lookup, and Hybrid modes with 100% lossless GPU cache
//!   rollback.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{Arc, Mutex},
};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig,
};
use half::bf16;
use siphon::SamplingParams;
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalMoeKind, KernelJitCache, canonical_bundle_spec_for_dsv41,
};

use crate::{
    absvq::{ABSVQ_4D256_CB, ABSVQ_4096_CB},
    dflash2_generic::{
        Dflash2DraftStep, Dflash2VerifyOutcome, verify_dflash2_greedy, verify_dflash2_stochastic,
    },
    dsv41::{
        DSparkDrafter, DSparkState, Dfly2Drafter, Dfly2TargetLayerContext, Dsv41CaptureOpts,
        Dsv41Config, Dsv41Dflash2Bridge, Dsv41Dfly2TargetState, Dsv41EngramTable,
        Dsv41ExpertWeight, Dsv41LinearWeight, Dsv41ModelWeights, Dsv41ScoringFunc, Dsv41SpecMode,
        Dsv41SpecStats, Dsv41StageBoundary, Dsv41StageOutput, Dsv41StepOutput,
        cpu::{precompute_rope_inv_freq, rms_norm_f32, select_candidate_blocks},
        pp_net::Dsv41Stage0Client,
        spec::verify_full_vocab_coupled,
    },
    engram::NgramHashState,
    gpu::{Gpu, KernelArgs, load_module},
    host_sampling::{argmax_f32, sample_logits_host},
    nvfp4_host::bf16_bits_to_f32,
    prompt_lookup::{MAX_LOOKUP_DRAFT, PromptLookup},
};

#[inline]
const fn lcfg(grid: (u32, u32, u32), block: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    }
}

#[inline]
fn f32_slice_to_bf16_bits(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
}

#[inline]
fn bf16_bits_slice_to_f32(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&b| bf16_bits_to_f32(b)).collect()
}

#[inline]
fn to_i32(v: usize) -> i32 {
    i32::try_from(v).expect("KV index fits in i32")
}

// ---------------------------------------------------------------------------
// 1. Canonical Laminar CUDA Kernel Bindings
// ---------------------------------------------------------------------------

/// Loaded canonical Laminar `laminar_*` CUDA functions for DeepSeek-V4.1-Flash.
pub struct Dsv41CudaKernels {
    pub rmsnorm_bf16: CudaFunction,
    pub gemm_bf16: CudaFunction,
    pub gemm_bf16_small_n: CudaFunction,
    pub gemm_fp8_b32_ue8m0_bf16: CudaFunction,
    pub add_inplace_bf16: CudaFunction,
    pub mhc_sinkhorn_f32: CudaFunction,
    pub mhc_pre_bf16: CudaFunction,
    pub mhc_post_bf16: CudaFunction,
    pub gated_stream_inject_bf16: CudaFunction,
    pub rope_interleaved_partial_bf16: CudaFunction,
    pub sparse_kv_attn_sink_bf16: CudaFunction,
    pub indexer_score_bf16: CudaFunction,
    pub moe_router_group_topk: CudaFunction,
    pub clipped_swiglu_bf16: CudaFunction,
    pub fwht256_bf16_to_f32: Option<CudaFunction>,
    pub moe_absvq4d256_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4d256_w2_combine: Option<CudaFunction>,
    pub moe_absvq4096_gate_up_swiglu: Option<CudaFunction>,
    pub moe_absvq4096_w2_combine: Option<CudaFunction>,
    pub moe_mxfp4_gate_up_swiglu: Option<CudaFunction>,
    pub moe_mxfp4_w2_combine: Option<CudaFunction>,
    pub moe_nvfp4_pe_gate_up_swiglu: Option<CudaFunction>,
    pub moe_nvfp4_pe_w2_combine: Option<CudaFunction>,
    pub moe_bf16_gate_up_swiglu: Option<CudaFunction>,
    pub moe_bf16_down_combine: Option<CudaFunction>,
    _module: Arc<CudaModule>,
}

impl Dsv41CudaKernels {
    /// Compiles (or hits disk cache for) the exact minimal canonical CUDA bundle for
    /// `bundle_spec` via [`KernelJitCache`] and binds all `laminar_*` entry points.
    pub fn compile_and_load(gpu: &Gpu, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let target = gpu.arch_caps().to_engine_target();
        let cache = KernelJitCache::default_root();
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
        let module = load_module(gpu.context(), stem, &cubin_bytes)?;
        Self::load(module, bundle_spec)
    }

    fn load(module: Arc<CudaModule>, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let req = |name: &str| {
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
        Ok(Self {
            rmsnorm_bf16: req("laminar_rmsnorm_bf16")?,
            gemm_bf16: req("laminar_gemm_bf16")?,
            gemm_bf16_small_n: req("laminar_gemm_bf16_small_n")?,
            gemm_fp8_b32_ue8m0_bf16: req("laminar_gemm_fp8_b32_ue8m0_bf16")?,
            add_inplace_bf16: req("laminar_add_inplace_bf16")?,
            mhc_sinkhorn_f32: req("laminar_mhc_sinkhorn_f32")?,
            mhc_pre_bf16: req("laminar_mhc_pre_bf16")?,
            mhc_post_bf16: req("laminar_mhc_post_bf16")?,
            gated_stream_inject_bf16: req("laminar_gated_stream_inject_bf16")?,
            rope_interleaved_partial_bf16: req("laminar_rope_interleaved_partial_bf16")?,
            sparse_kv_attn_sink_bf16: req("laminar_sparse_kv_attn_sink_bf16")?,
            indexer_score_bf16: req("laminar_indexer_score_bf16")?,
            moe_router_group_topk: req("laminar_moe_router_group_topk")?,
            clipped_swiglu_bf16: req("laminar_clipped_swiglu_bf16")?,
            fwht256_bf16_to_f32: opt("laminar_fwht256_bf16_to_f32")?,
            moe_absvq4d256_gate_up_swiglu: opt("laminar_moe_absvq4d256_gate_up_swiglu")?,
            moe_absvq4d256_w2_combine: opt("laminar_moe_absvq4d256_w2_combine")?,
            // Optional forward-binding: binds automatically as soon as Laminar emits
            // `laminar_moe_absvq4096_gate_up_swiglu` in the canonical bundle; until then
            // `run_layer_moe_gpu` uses a clean host fallback for AbsVQ-8D-4096 w1/w3.
            moe_absvq4096_gate_up_swiglu: module
                .load_function("laminar_moe_absvq4096_gate_up_swiglu")
                .ok(),
            moe_absvq4096_w2_combine: opt("laminar_moe_absvq4096_w2_combine")?,
            moe_mxfp4_gate_up_swiglu: opt("laminar_moe_mxfp4_gate_up_swiglu")?,
            moe_mxfp4_w2_combine: opt("laminar_moe_mxfp4_w2_combine")?,
            moe_nvfp4_pe_gate_up_swiglu: opt("laminar_moe_nvfp4_pe_gate_up_swiglu")?,
            moe_nvfp4_pe_w2_combine: opt("laminar_moe_nvfp4_pe_w2_combine")?,
            moe_bf16_gate_up_swiglu: opt("laminar_moe_bf16_gate_up_swiglu")?,
            moe_bf16_down_combine: opt("laminar_moe_bf16_down_combine")?,
            _module: module,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_rmsnorm(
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

    fn launch_linear(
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
                        lcfg(((*out_dim as u32).div_ceil(4), m as u32, 1), (128, 1, 1)),
                    )
                }
            }
        }
    }

    fn launch_add_inplace(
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

    fn launch_clipped_swiglu(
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
    fn launch_mhc_sinkhorn(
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
    fn launch_mhc_pre(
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

    #[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
    fn launch_mhc_post(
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
    fn launch_gated_stream_inject(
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
    fn launch_rope_partial(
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
    fn launch_indexer_score(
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
    fn launch_sparse_kv_attn_sink(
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
    fn launch_moe_router_group_topk(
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

// ---------------------------------------------------------------------------
// 2. GPU Weight Representations
// ---------------------------------------------------------------------------

enum GpuLinearWeight {
    Bf16 {
        data: CudaSlice<u16>,
        out_dim: usize,
        in_dim: usize,
    },
    Fp8B32Ue8m0 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
        s_stride: usize,
    },
}

impl GpuLinearWeight {
    fn upload(stream: &Arc<CudaStream>, w: &Dsv41LinearWeight) -> Result<Self> {
        match w {
            Dsv41LinearWeight::Bf16 {
                data,
                out_dim,
                in_dim,
            } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
            }),
            Dsv41LinearWeight::Fp32 {
                data,
                out_dim,
                in_dim,
            } => {
                let bf16_data = f32_slice_to_bf16_bits(data);
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&bf16_data)?,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
            } => Ok(Self::Fp8B32Ue8m0 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
                out_dim: *out_dim,
                in_dim: *in_dim,
                s_stride: in_dim.div_ceil(32),
            }),
        }
    }

    /// Splits a contiguous row-major weight `[total_out, in_dim]` into row slice `[row_start..row_end)`.
    fn upload_row_slice(
        stream: &Arc<CudaStream>,
        w: &Dsv41LinearWeight,
        row_start: usize,
        row_len: usize,
    ) -> Result<Self> {
        let in_dim = w.in_dim();
        ensure!(row_start + row_len <= w.out_dim());
        match w {
            Dsv41LinearWeight::Bf16 { data, .. } => {
                let slice = &data[row_start * in_dim..(row_start + row_len) * in_dim];
                Ok(Self::Bf16 {
                    data: stream.clone_htod(slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp32 { data, .. } => {
                let slice = f32_slice_to_bf16_bits(
                    &data[row_start * in_dim..(row_start + row_len) * in_dim],
                );
                Ok(Self::Bf16 {
                    data: stream.clone_htod(&slice)?,
                    out_dim: row_len,
                    in_dim,
                })
            }
            Dsv41LinearWeight::Fp8B32Ue8m0 { weight, scale, .. } => {
                let s_stride = in_dim.div_ceil(32);
                if row_start.is_multiple_of(32) {
                    let w_slice = &weight[row_start * in_dim..(row_start + row_len) * in_dim];
                    let sb0 = row_start / 32;
                    let sb_len = row_len.div_ceil(32);
                    let s_slice = &scale[sb0 * s_stride..(sb0 + sb_len) * s_stride];
                    Ok(Self::Fp8B32Ue8m0 {
                        weight: stream.clone_htod(w_slice)?,
                        scale: stream.clone_htod(s_slice)?,
                        out_dim: row_len,
                        in_dim,
                        s_stride,
                    })
                } else {
                    // Unaligned block-32 split fallback: dequantize slice rows to BF16.
                    let mut bf16_rows = vec![0u16; row_len * in_dim];
                    for r in 0..row_len {
                        let gr = row_start + r;
                        let s_row = (gr / 32) * s_stride;
                        for c in 0..in_dim {
                            let sc = crate::nvfp4_host::ue8m0_to_f32(scale[s_row + c / 32]);
                            let v =
                                crate::nvfp4_host::fp8_e4m3_to_f32(weight[gr * in_dim + c]) * sc;
                            bf16_rows[r * in_dim + c] = bf16::from_f32(v).to_bits();
                        }
                    }
                    Ok(Self::Bf16 {
                        data: stream.clone_htod(&bf16_rows)?,
                        out_dim: row_len,
                        in_dim,
                    })
                }
            }
        }
    }

    const fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } | Self::Fp8B32Ue8m0 { out_dim, .. } => *out_dim,
        }
    }
}

enum GpuExpertWeight {
    Bf16 {
        data: CudaSlice<u16>,
    },
    Nvfp4Pe {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
        gs2: CudaSlice<f32>,
    },
    Mxfp4 {
        weight: CudaSlice<u8>,
        scale: CudaSlice<u8>,
    },
    AbsVq4d256 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
    AbsVq4096 {
        codes: CudaSlice<u8>,
        scales: CudaSlice<u16>,
        group_shift: u32,
    },
}

impl GpuExpertWeight {
    fn upload(stream: &Arc<CudaStream>, w: &Dsv41ExpertWeight) -> Result<Self> {
        match w {
            Dsv41ExpertWeight::Bf16 { data, .. } => Ok(Self::Bf16 {
                data: stream.clone_htod(data)?,
            }),
            Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                ..
            } => Ok(Self::Nvfp4Pe {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(weight_scale)?,
                gs2: stream.clone_htod(weight_scale_2)?,
            }),
            Dsv41ExpertWeight::Mxfp4 { weight, scale, .. } => Ok(Self::Mxfp4 {
                weight: stream.clone_htod(weight)?,
                scale: stream.clone_htod(scale)?,
            }),
            Dsv41ExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4d256 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
            Dsv41ExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
                ..
            } => Ok(Self::AbsVq4096 {
                codes: stream.clone_htod(codes)?,
                scales: stream.clone_htod(scales)?,
                group_shift: *group_shift,
            }),
        }
    }
}

struct GpuHcWeights {
    fn_w_bf16: GpuLinearWeight,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

struct GpuEngramWeights {
    layer_hash_index: usize,
    /// Host NVMe disk store or synthetic table (`0 B` VRAM for the 104.5 GB tables).
    table: Dsv41EngramTable,
    /// Key projection `[hc * d, engram_in_dim]` (split from `wkv` for contiguous `[L, hc, d]`).
    wk: GpuLinearWeight,
    /// Value projection `[d, engram_in_dim]` (split from `wkv` for contiguous `[L, d]`).
    wv: GpuLinearWeight,
    /// Pre-multiplied `q_weight * k_weight` `[hc * d]` BF16 on GPU.
    qk_weight: CudaSlice<u16>,
}

struct GpuCompressorWeights {
    norm_bf16: CudaSlice<u16>,
    norm_f32: Vec<f32>,
    wkv: GpuLinearWeight,
    wgate: Option<GpuLinearWeight>,
}

struct GpuIndexerWeights {
    owns_k: bool,
    wq_b: GpuLinearWeight,
    weights_proj: GpuLinearWeight,
    wk: Option<GpuLinearWeight>,
    k_norm_bf16: Option<CudaSlice<u16>>,
}

struct GpuAttentionWeights {
    attn_sink: CudaSlice<f32>,
    wq_a: GpuLinearWeight,
    q_norm: CudaSlice<u16>,
    wq_b: GpuLinearWeight,
    wkv: GpuLinearWeight,
    kv_norm: CudaSlice<u16>,
    wo_a_groups: Vec<GpuLinearWeight>,
    wo_b: GpuLinearWeight,
    compressor: Option<GpuCompressorWeights>,
    indexer: Option<GpuIndexerWeights>,
}

struct GpuMoeWeights {
    gate_weight: GpuLinearWeight,
    gate_bias: CudaSlice<f32>,
    experts_w1: GpuExpertWeight,
    experts_w2: GpuExpertWeight,
    experts_w3: GpuExpertWeight,
    shared_w1: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    shared_w3: GpuLinearWeight,
}

struct GpuLayerWeights {
    layer_id: usize,
    engram: Option<GpuEngramWeights>,
    attn_norm: CudaSlice<u16>,
    attn: GpuAttentionWeights,
    ffn_norm: CudaSlice<u16>,
    ffn: GpuMoeWeights,
    hc_attn: GpuHcWeights,
    hc_ffn: GpuHcWeights,
}

struct RopeTableGpu {
    inv_freq: Vec<f32>,
    max_pos: usize,
    cos: CudaSlice<f32>,
    sin: CudaSlice<f32>,
}

impl RopeTableGpu {
    fn new(stream: &Arc<CudaStream>, inv_freq: Vec<f32>, initial_max_pos: usize) -> Result<Self> {
        let max_pos = initial_max_pos.max(64);
        let (cos_h, sin_h) = Self::build_host_tables(&inv_freq, max_pos);
        Ok(Self {
            inv_freq,
            max_pos,
            cos: stream.clone_htod(&cos_h)?,
            sin: stream.clone_htod(&sin_h)?,
        })
    }

    fn build_host_tables(inv_freq: &[f32], max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            let pf = p as f32;
            for &freq in inv_freq {
                let ang = pf * freq;
                cos.push(ang.cos());
                sin.push(ang.sin());
            }
        }
        (cos, sin)
    }

    fn ensure_len(&mut self, stream: &Arc<CudaStream>, required_pos: usize) -> Result<()> {
        if required_pos <= self.max_pos {
            return Ok(());
        }
        let next_cap = required_pos.next_power_of_two().max(self.max_pos * 2);
        let (cos_h, sin_h) = Self::build_host_tables(&self.inv_freq, next_cap);
        self.cos = stream.clone_htod(&cos_h)?;
        self.sin = stream.clone_htod(&sin_h)?;
        self.max_pos = next_cap;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. Per-Sequence GPU KV / Compressor / Indexer State & Lossless Rollback
// ---------------------------------------------------------------------------

struct GpuLayerKvState {
    compress_ratio: usize,
    window_size: usize,
    head_dim: usize,
    index_head_dim: usize,
    is_kv_source: bool,
    window_kv_gpu: CudaSlice<u16>,
    compress_kv_gpu: CudaSlice<u16>,
    compress_kv_cap: usize,
    compress_len: usize,
    index_k_gpu: CudaSlice<u16>,
    index_k_cap: usize,
    index_k_len: usize,
    comp_kv_state: Vec<f32>,
    comp_score_state: Vec<f32>,
}

impl GpuLayerKvState {
    fn new(stream: &Arc<CudaStream>, cfg: &Dsv41Config, layer_id: usize) -> Result<Self> {
        let ratio = cfg.compress_ratio(layer_id);
        let is_kv_src = cfg.is_kv_source(layer_id);
        let win = cfg.sliding_window;
        let hd = cfg.head_dim;
        let idx_hd = cfg.index_head_dim;
        let init_comp_cap = if is_kv_src { 256 } else { 0 };
        let (comp_kv_state, comp_score_state) = if is_kv_src && ratio > 1 {
            (
                vec![0.0f32; ratio * hd],
                vec![f32::NEG_INFINITY; ratio * hd],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            compress_ratio: ratio,
            window_size: win,
            head_dim: hd,
            index_head_dim: idx_hd,
            is_kv_source: is_kv_src,
            window_kv_gpu: stream.alloc_zeros::<u16>(win * hd)?,
            compress_kv_gpu: stream.alloc_zeros::<u16>((init_comp_cap * hd).max(1))?,
            compress_kv_cap: init_comp_cap,
            compress_len: 0,
            index_k_gpu: stream.alloc_zeros::<u16>((init_comp_cap * idx_hd).max(1))?,
            index_k_cap: init_comp_cap,
            index_k_len: 0,
            comp_kv_state,
            comp_score_state,
        })
    }

    fn reset(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        let zeros = vec![0u16; self.window_size * self.head_dim];
        stream.memcpy_htod(&zeros, &mut self.window_kv_gpu)?;
        self.compress_len = 0;
        self.index_k_len = 0;
        self.comp_kv_state.fill(0.0);
        self.comp_score_state.fill(f32::NEG_INFINITY);
        Ok(())
    }

    fn ensure_compress_cap(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed <= self.compress_kv_cap {
            return Ok(());
        }
        let next_cap = needed
            .next_power_of_two()
            .max(self.compress_kv_cap * 2)
            .max(64);
        let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.head_dim)?;
        if self.compress_len > 0 {
            let copy_elems = self.compress_len * self.head_dim;
            stream.memcpy_dtod(
                &self.compress_kv_gpu.slice(0..copy_elems),
                &mut new_buf.slice_mut(0..copy_elems),
            )?;
        }
        self.compress_kv_gpu = new_buf;
        self.compress_kv_cap = next_cap;
        Ok(())
    }

    fn ensure_index_k_cap(&mut self, stream: &Arc<CudaStream>, needed: usize) -> Result<()> {
        if needed <= self.index_k_cap {
            return Ok(());
        }
        let next_cap = needed.next_power_of_two().max(self.index_k_cap * 2).max(64);
        let mut new_buf = stream.alloc_zeros::<u16>(next_cap * self.index_head_dim)?;
        if self.index_k_len > 0 {
            let copy_elems = self.index_k_len * self.index_head_dim;
            stream.memcpy_dtod(
                &self.index_k_gpu.slice(0..copy_elems),
                &mut new_buf.slice_mut(0..copy_elems),
            )?;
        }
        self.index_k_gpu = new_buf;
        self.index_k_cap = next_cap;
        Ok(())
    }
}

struct GpuCacheSnapshot {
    start_pos: usize,
    end_pos: usize,
    /// Per local stage layer: `(slot, overwritten_bf16_row)` for each step `t in 0..steps`.
    win_undo: Vec<Vec<(usize, Vec<u16>)>>,
    /// Per local stage layer (`is_kv_source && ratio > 1`): `(kv_state, score_state)` at every
    /// `delta in 0..=steps`.
    comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    prev_dfly2_topk_idxs: BTreeMap<usize, Vec<u32>>,
    prev_final_norm_hidden: Vec<f32>,
    dfly2_topk_history: BTreeMap<usize, Vec<Vec<u32>>>,
    final_norm_history: Vec<Vec<f32>>,
}

/// Mutable per-sequence GPU inference state for one DeepSeek-V4.1 CUDA stage (or full model).
pub struct Dsv41CudaState {
    stream: Arc<CudaStream>,
    pub seq_len: usize,
    pub stage_start: usize,
    pub stage_end: usize,
    layers: Vec<GpuLayerKvState>,
    pub engram_hash: Option<NgramHashState>,
    pub dfly2_last_topk_idxs: BTreeMap<usize, Vec<u32>>,
    pub dfly2_last_final_norm_hidden: Vec<f32>,
    last_snapshot: Option<GpuCacheSnapshot>,
}

impl Dsv41CudaState {
    /// Clears all GPU KV, Compressor, Indexer, Engram, and DFly-2 caches for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.seq_len = 0;
        for l in &mut self.layers {
            l.reset(&self.stream)?;
        }
        if let Some(ref mut eh) = self.engram_hash {
            eh.reset();
        }
        self.dfly2_last_topk_idxs.clear();
        self.dfly2_last_final_norm_hidden.clear();
        self.last_snapshot = None;
        Ok(())
    }

    /// Rewinds GPU SWA rings, compressed KV lengths, indexer K lengths, `r=2` Compressor state,
    /// Engram n-gram cursor, and DFly-2 last-token state back to `new_len` — 100% lossless.
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        if new_len == self.seq_len {
            return Ok(());
        }
        let snap = self
            .last_snapshot
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("rollback_to({new_len}) called without snapshot"))?;
        ensure!(
            new_len >= snap.start_pos && new_len <= snap.end_pos && self.seq_len == snap.end_pos,
            "rollback_to({new_len}) outside snapshot range [{}..={}] (seq_len={})",
            snap.start_pos,
            snap.end_pos,
            self.seq_len
        );
        let delta = new_len - snap.start_pos;
        let steps = snap.end_pos - snap.start_pos;

        for (li, layer) in self.layers.iter_mut().enumerate() {
            let hd = layer.head_dim;
            for t in (delta..steps).rev() {
                let (slot, ref prev_bf16) = snap.win_undo[li][t];
                self.stream.memcpy_htod(
                    prev_bf16,
                    &mut layer.window_kv_gpu.slice_mut(slot * hd..(slot + 1) * hd),
                )?;
            }
            if let Some(target_comp) = new_len.checked_div(layer.compress_ratio) {
                if layer.compress_len > target_comp {
                    layer.compress_len = target_comp;
                }
                if layer.index_k_len > target_comp {
                    layer.index_k_len = target_comp;
                }
                if !snap.comp_states[li].is_empty() {
                    let (ref kvs, ref scs) = snap.comp_states[li][delta];
                    layer.comp_kv_state.copy_from_slice(kvs);
                    layer.comp_score_state.copy_from_slice(scs);
                }
            }
        }

        if let Some(ref mut eh) = self.engram_hash {
            eh.truncate(new_len);
        }

        if delta == 0 {
            self.dfly2_last_topk_idxs = snap.prev_dfly2_topk_idxs.clone();
            self.dfly2_last_final_norm_hidden = snap.prev_final_norm_hidden.clone();
        } else {
            self.dfly2_last_topk_idxs.clear();
            for (&layer_id, hist) in &snap.dfly2_topk_history {
                self.dfly2_last_topk_idxs
                    .insert(layer_id, hist[delta - 1].clone());
            }
            if !snap.final_norm_history.is_empty() {
                self.dfly2_last_final_norm_hidden = snap.final_norm_history[delta - 1].clone();
            }
        }

        self.seq_len = new_len;
        self.last_snapshot = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 4. DeepSeek-V4.1 CUDA Engine
// ---------------------------------------------------------------------------

/// Live NVIDIA CUDA engine for a full DeepSeek-V4.1 model or pipeline stage `[stage_start..stage_end)`.
pub struct Dsv41CudaEngine {
    gpu: Gpu,
    kernels: Dsv41CudaKernels,
    weights: Arc<Dsv41ModelWeights>,
    layers: Vec<GpuLayerWeights>,
    final_norm: Option<CudaSlice<u16>>,
    head: Option<GpuLinearWeight>,
    ones_hc_dim: CudaSlice<u16>,
    absvq_4d256_cb: CudaSlice<u8>,
    absvq_4096_cb: CudaSlice<u8>,
    swa_rope: Mutex<RopeTableGpu>,
    compress_rope: Mutex<RopeTableGpu>,
}

impl Dsv41CudaEngine {
    /// Uploads `weights` (for the stage range `weights.stage_start..weights.stage_end`) onto CUDA
    /// device `device_ordinal`, compiles/caches the minimal canonical Laminar kernel bundle, and
    /// prepares GPU RoPE tables and universal AbsVQ codebooks.
    #[expect(
        clippy::too_many_lines,
        reason = "uploads full stage weights, codebooks, and RoPE tables cleanly onto CUDA"
    )]
    pub fn new(weights: Arc<Dsv41ModelWeights>, device_ordinal: usize) -> Result<Self> {
        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for DeepSeek-V4.1"))?;
        let stream = gpu.stream();
        let cfg = &weights.config;

        // Detect exact MoE expert formats present in this stage to keep the canonical bundle lean.
        let mut has_bf16_exp = false;
        let mut has_absvq = false;
        let mut has_mxfp4 = false;
        let mut has_nvfp4_pe = false;
        let inspect_exp =
            |ew: &Dsv41ExpertWeight, bf: &mut bool, av: &mut bool, mx: &mut bool, nv: &mut bool| {
                match ew {
                    Dsv41ExpertWeight::Bf16 { .. } => *bf = true,
                    Dsv41ExpertWeight::AbsVq4d256 { .. } | Dsv41ExpertWeight::AbsVq4096 { .. } => {
                        *av = true;
                    }
                    Dsv41ExpertWeight::Mxfp4 { .. } => *mx = true,
                    Dsv41ExpertWeight::Nvfp4 { .. } => *nv = true,
                }
            };
        for lw in &weights.layers {
            inspect_exp(
                &lw.ffn.experts_w1,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w2,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
            inspect_exp(
                &lw.ffn.experts_w3,
                &mut has_bf16_exp,
                &mut has_absvq,
                &mut has_mxfp4,
                &mut has_nvfp4_pe,
            );
        }
        let mut bundle_spec = canonical_bundle_spec_for_dsv41(has_absvq, has_mxfp4, has_nvfp4_pe);
        if has_bf16_exp && (has_absvq || has_mxfp4 || has_nvfp4_pe) {
            bundle_spec.moe = CanonicalMoeKind::All;
        }
        let kernels = Dsv41CudaKernels::compile_and_load(&gpu, &bundle_spec)?;

        // Upload per-layer weights.
        let hc = cfg.hc_mult;
        let d = cfg.hidden_size;
        let mix_hc = (2 + hc) * hc;
        let mut gpu_layers = Vec::with_capacity(weights.layers.len());
        for lw in &weights.layers {
            let engram = if let Some(ref eng) = lw.engram {
                let wk = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, 0, hc * d)?;
                let wv = GpuLinearWeight::upload_row_slice(stream, &eng.wkv, hc * d, d)?;
                let qk_prod: Vec<u16> = eng
                    .q_weight
                    .iter()
                    .zip(&eng.k_weight)
                    .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
                    .collect();
                Some(GpuEngramWeights {
                    layer_hash_index: eng.layer_hash_index,
                    table: eng.table.clone(),
                    wk,
                    wv,
                    qk_weight: stream.clone_htod(&qk_prod)?,
                })
            } else {
                None
            };

            let mut wo_a_groups = Vec::with_capacity(cfg.o_groups);
            for g in 0..cfg.o_groups {
                wo_a_groups.push(GpuLinearWeight::upload_row_slice(
                    stream,
                    &lw.attn.wo_a,
                    g * cfg.o_lora_rank,
                    cfg.o_lora_rank,
                )?);
            }

            let compressor = if let Some(ref comp) = lw.attn.compressor {
                Some(GpuCompressorWeights {
                    norm_bf16: stream.clone_htod(&f32_slice_to_bf16_bits(&comp.norm))?,
                    norm_f32: comp.norm.clone(),
                    wkv: GpuLinearWeight::upload(stream, &comp.wkv)?,
                    wgate: comp
                        .wgate
                        .as_ref()
                        .map(|wg| GpuLinearWeight::upload(stream, wg))
                        .transpose()?,
                })
            } else {
                None
            };

            let indexer = if let Some(ref idx) = lw.attn.indexer {
                Some(GpuIndexerWeights {
                    owns_k: idx.owns_k,
                    wq_b: GpuLinearWeight::upload(stream, &idx.wq_b)?,
                    weights_proj: GpuLinearWeight::upload(stream, &idx.weights_proj)?,
                    wk: idx
                        .wk
                        .as_ref()
                        .map(|w| GpuLinearWeight::upload(stream, w))
                        .transpose()?,
                    k_norm_bf16: idx
                        .k_norm
                        .as_ref()
                        .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
                        .transpose()?,
                })
            } else {
                None
            };

            let attn = GpuAttentionWeights {
                attn_sink: stream.clone_htod(&lw.attn.attn_sink)?,
                wq_a: GpuLinearWeight::upload(stream, &lw.attn.wq_a)?,
                q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.q_norm))?,
                wq_b: GpuLinearWeight::upload(stream, &lw.attn.wq_b)?,
                wkv: GpuLinearWeight::upload(stream, &lw.attn.wkv)?,
                kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn.kv_norm))?,
                wo_a_groups,
                wo_b: GpuLinearWeight::upload(stream, &lw.attn.wo_b)?,
                compressor,
                indexer,
            };

            let ffn = GpuMoeWeights {
                gate_weight: GpuLinearWeight::upload(stream, &lw.ffn.gate_weight)?,
                gate_bias: stream.clone_htod(&lw.ffn.gate_bias)?,
                experts_w1: GpuExpertWeight::upload(stream, &lw.ffn.experts_w1)?,
                experts_w2: GpuExpertWeight::upload(stream, &lw.ffn.experts_w2)?,
                experts_w3: GpuExpertWeight::upload(stream, &lw.ffn.experts_w3)?,
                shared_w1: GpuLinearWeight::upload(stream, &lw.ffn.shared_w1)?,
                shared_w2: GpuLinearWeight::upload(stream, &lw.ffn.shared_w2)?,
                shared_w3: GpuLinearWeight::upload(stream, &lw.ffn.shared_w3)?,
            };

            let upload_hc = |hc_w: &crate::dsv41::weights::Dsv41HcWeights| -> Result<GpuHcWeights> {
                let fn_bf16 = Dsv41LinearWeight::Bf16 {
                    data: f32_slice_to_bf16_bits(&hc_w.fn_w),
                    out_dim: mix_hc,
                    in_dim: hc * d,
                };
                Ok(GpuHcWeights {
                    fn_w_bf16: GpuLinearWeight::upload(stream, &fn_bf16)?,
                    base: stream.clone_htod(&hc_w.base)?,
                    scale: stream.clone_htod(&hc_w.scale)?,
                })
            };

            gpu_layers.push(GpuLayerWeights {
                layer_id: lw.layer_id,
                engram,
                attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.attn_norm))?,
                attn,
                ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(&lw.ffn_norm))?,
                ffn,
                hc_attn: upload_hc(&lw.hc_attn)?,
                hc_ffn: upload_hc(&lw.hc_ffn)?,
            });
        }

        let final_norm = weights
            .norm
            .as_ref()
            .map(|n| stream.clone_htod(&f32_slice_to_bf16_bits(n)))
            .transpose()?;
        let head = weights
            .head
            .as_ref()
            .map(|h| GpuLinearWeight::upload(stream, h))
            .transpose()?;

        let ones_hc = vec![bf16::ONE.to_bits(); hc * d];
        let ones_hc_dim = stream.clone_htod(&ones_hc)?;
        let absvq_4d256_cb = stream.clone_htod(ABSVQ_4D256_CB.as_slice())?;
        let absvq_4096_cb = stream.clone_htod(ABSVQ_4096_CB.as_slice())?;

        let swa_inv = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            0,
            1.0,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let comp_inv = precompute_rope_inv_freq(
            cfg.qk_rope_head_dim,
            cfg.compress_rope_theta,
            cfg.rope_scaling.original_max_position_embeddings,
            cfg.rope_scaling.factor,
            cfg.rope_scaling.beta_fast,
            cfg.rope_scaling.beta_slow,
        );
        let init_rope = cfg.max_position_embeddings.clamp(256, 4096);
        let swa_rope = RopeTableGpu::new(stream, swa_inv, init_rope)?;
        let compress_rope = RopeTableGpu::new(stream, comp_inv, init_rope)?;

        Ok(Self {
            gpu,
            kernels,
            weights,
            layers: gpu_layers,
            final_norm,
            head,
            ones_hc_dim,
            absvq_4d256_cb,
            absvq_4096_cb,
            swa_rope: Mutex::new(swa_rope),
            compress_rope: Mutex::new(compress_rope),
        })
    }

    #[must_use]
    pub fn config(&self) -> &Dsv41Config {
        &self.weights.config
    }

    #[must_use]
    pub fn weights(&self) -> &Arc<Dsv41ModelWeights> {
        &self.weights
    }

    #[must_use]
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    #[must_use]
    pub fn kernels(&self) -> &Dsv41CudaKernels {
        &self.kernels
    }

    /// Allocates fresh per-sequence GPU KV / Compressor / Indexer / Engram state for this stage.
    pub fn new_state(&self) -> Result<Dsv41CudaState> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let mut layers = Vec::with_capacity(self.weights.layers.len());
        for l in self.weights.stage_start..self.weights.stage_end {
            layers.push(GpuLayerKvState::new(stream, cfg, l)?);
        }
        let has_stage_engram = self.layers.iter().any(|l| l.engram.is_some());
        let engram_hash = if has_stage_engram {
            let layout = cfg
                .engram_layout()?
                .ok_or_else(|| anyhow::anyhow!("engram layer present without valid layout"))?;
            let (token_map, compressed_vocab) = self
                .weights
                .engram_token_map
                .clone()
                .ok_or_else(|| anyhow::anyhow!("missing engram_token_map"))?;
            Some(NgramHashState::new(
                layout,
                token_map,
                compressed_vocab,
                cfg.engram_pad_token_id,
            )?)
        } else {
            None
        };
        Ok(Dsv41CudaState {
            stream: Arc::clone(stream),
            seq_len: 0,
            stage_start: self.weights.stage_start,
            stage_end: self.weights.stage_end,
            layers,
            engram_hash,
            dfly2_last_topk_idxs: BTreeMap::new(),
            dfly2_last_final_norm_hidden: Vec::new(),
            last_snapshot: None,
        })
    }

    /// Runs this stage on CUDA GPU over `seq_len` tokens starting at `start_pos`.
    ///
    /// Supports both single-stage full execution (`0..num_hidden_layers`) and arbitrary
    /// multi-stage Pipeline Parallelism (`stage_start..stage_end`), exchanging
    /// [`Dsv41StageBoundary`] (`h`, `pre_mix`) cleanly across stages.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full GPU stage execution: Engram prefetch/inject, mHC, SWA+Compressor+Indexer+SparseAttn, MoE, captures, and rollback"
    )]
    pub fn forward_stage_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: Option<&[u32]>,
        boundary_in: Option<&Dsv41StageBoundary>,
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let mix_hc = (2 + hc) * hc;
        let is_first = self.weights.stage_start == 0;
        let is_last = self.weights.stage_end == cfg.num_hidden_layers;

        ensure!(
            start_pos == state.seq_len,
            "start_pos ({start_pos}) != state.seq_len ({})",
            state.seq_len
        );

        let (seq_len, mut h_gpu, mut pre_mix_gpu) = if is_first {
            let toks = input_ids.ok_or_else(|| anyhow::anyhow!("stage 0 requires input_ids"))?;
            let embed = self
                .weights
                .embed
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("stage 0 missing embed"))?;
            let sl = toks.len();
            ensure!(sl > 0, "seq_len must be positive");
            let mut h_bf16 = vec![0u16; sl * hc * d];
            let mut row_f32 = vec![0.0f32; d];
            for (t, &tok) in toks.iter().enumerate() {
                embed.embed_row(tok as usize, &mut row_f32)?;
                for c in 0..hc {
                    let dst = &mut h_bf16[(t * hc + c) * d..(t * hc + c + 1) * d];
                    for (o, &v) in dst.iter_mut().zip(&row_f32) {
                        *o = bf16::from_f32(v).to_bits();
                    }
                }
            }
            let mut pm = vec![0.0f32; sl * hc];
            for t in 0..sl {
                pm[t * hc] = 1.0;
            }
            (sl, stream.clone_htod(&h_bf16)?, stream.clone_htod(&pm)?)
        } else {
            let b = boundary_in
                .ok_or_else(|| anyhow::anyhow!("downstream stage requires boundary_in"))?;
            ensure!(
                b.hc_mult == hc && b.dim == d,
                "stage boundary shape mismatch"
            );
            ensure!(b.seq_len > 0, "seq_len must be positive");
            let h_bf16 = f32_slice_to_bf16_bits(&b.h);
            (
                b.seq_len,
                stream.clone_htod(&h_bf16)?,
                stream.clone_htod(&b.pre_mix)?,
            )
        };

        // Ensure GPU RoPE cos/sin tables cover [0 .. start_pos + seq_len].
        let max_needed_pos = start_pos + seq_len + 1;
        self.swa_rope
            .lock()
            .expect("swa_rope lock")
            .ensure_len(stream, max_needed_pos)?;
        self.compress_rope
            .lock()
            .expect("compress_rope lock")
            .ensure_len(stream, max_needed_pos)?;

        // Compute Engram hashes at step start and immediately prefetch NVMe rows asynchronously
        // so disk pread + striped LRU overlaps with GPU layers before the Engram layer(s).
        let engram_hashes = if let Some(ref mut eh) = state.engram_hash {
            let toks =
                input_ids.ok_or_else(|| anyhow::anyhow!("stage with Engram requires input_ids"))?;
            ensure!(toks.len() == seq_len);
            let hashes = eh.hash_tokens(toks, start_pos, None)?;
            for lw in &self.layers {
                if let Some(ref eng) = lw.engram
                    && let Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } = &eng.table
                {
                    store.prefetch_hashes(*store_layer_idx, &hashes[eng.layer_hash_index]);
                }
            }
            Some(hashes)
        } else {
            None
        };

        let pos_ids_host: Vec<u32> = (0..seq_len).map(|t| (start_pos + t) as u32).collect();
        let pos_ids_gpu = stream.clone_htod(&pos_ids_host)?;

        // Rollback snapshot recording.
        let n_local = self.layers.len();
        let mut win_undo: Vec<Vec<(usize, Vec<u16>)>> = if capture.record_rollback_snapshot {
            vec![Vec::with_capacity(seq_len); n_local]
        } else {
            Vec::new()
        };
        let mut comp_states: Vec<Vec<(Vec<f32>, Vec<f32>)>> = if capture.record_rollback_snapshot {
            (0..n_local)
                .map(|li| {
                    let ls = &state.layers[li];
                    if ls.is_kv_source && ls.compress_ratio > 1 {
                        let mut v = Vec::with_capacity(seq_len + 1);
                        v.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        v
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let prev_dfly2_topk_idxs = state.dfly2_last_topk_idxs.clone();
        let prev_final_norm_hidden = state.dfly2_last_final_norm_hidden.clone();

        // Capture accumulators.
        let mut dspark_per_target: Vec<Vec<f32>> = Vec::new();
        let mut dflash_taps: Vec<Vec<f32>> = vec![Vec::new(); capture.dflash_tap_layers.len()];
        let mut dfly2_topk_idxs_per_layer: BTreeMap<usize, Vec<Vec<u32>>> = BTreeMap::new();

        // Intra-stage shared attention state.
        let mut active_kv_source_local: Option<usize> = None;
        let mut active_topk_idxs: Vec<Vec<usize>> = vec![Vec::new(); seq_len];
        let mut active_candidates: Vec<Vec<bool>> = vec![Vec::new(); seq_len];

        // Reusable GPU scratch buffers for this forward call.
        let mut h_next_gpu = stream.alloc_zeros::<u16>(seq_len * hc * d)?;
        let h_normed_gpu = stream.alloc_zeros::<u16>(seq_len * hc * d)?;
        let mixes_bf16_gpu = stream.alloc_zeros::<u16>(seq_len * mix_hc)?;
        let mut mixes_f32_gpu = stream.alloc_zeros::<f32>(seq_len * mix_hc)?;
        let attn_pre_gpu = stream.alloc_zeros::<f32>(seq_len * hc)?;
        let attn_post_gpu = stream.alloc_zeros::<f32>(seq_len * hc)?;
        let attn_comb_gpu = stream.alloc_zeros::<f32>(seq_len * hc * hc)?;
        let mut ffn_pre_gpu = stream.alloc_zeros::<f32>(seq_len * hc)?;
        let ffn_post_gpu = stream.alloc_zeros::<f32>(seq_len * hc)?;
        let ffn_comb_gpu = stream.alloc_zeros::<f32>(seq_len * hc * hc)?;
        let pre_collapsed_gpu = stream.alloc_zeros::<u16>(seq_len * d)?;
        let x_in_gpu = stream.alloc_zeros::<u16>(seq_len * d)?;
        let sub_out_gpu = stream.alloc_zeros::<u16>(seq_len * d)?;

        // Attention scratch.
        let q_lora_raw_gpu = stream.alloc_zeros::<u16>(seq_len * cfg.q_lora_rank)?;
        let q_lora_gpu = stream.alloc_zeros::<u16>(seq_len * cfg.q_lora_rank)?;
        let q_gpu = stream.alloc_zeros::<u16>(seq_len * nh * hd)?;
        let wkv_raw_gpu = stream.alloc_zeros::<u16>(seq_len * hd)?;
        let wkv_normed_gpu = stream.alloc_zeros::<u16>(seq_len * hd)?;
        let attn_o_gpu = stream.alloc_zeros::<u16>(seq_len * nh * hd)?;
        let mut wo_proj_gpu =
            stream.alloc_zeros::<u16>(seq_len * cfg.o_groups * cfg.o_lora_rank)?;

        // MoE scratch.
        let inter = cfg.moe_intermediate_size;
        let max_exp = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts).max(1);
        let max_topk = cfg
            .num_experts_per_tok
            .max(cfg.dspark_num_experts_per_tok)
            .max(1);
        let router_logits_bf16_gpu = stream.alloc_zeros::<u16>(seq_len * max_exp)?;
        let mut router_logits_f32_gpu = stream.alloc_zeros::<f32>(seq_len * max_exp)?;
        let topk_ids_gpu = stream.alloc_zeros::<u32>(seq_len * max_topk)?;
        let topk_weights_gpu = stream.alloc_zeros::<f32>(seq_len * max_topk)?;
        let mut expert_hidden_gpu = stream.alloc_zeros::<u16>(seq_len * max_topk * inter)?;
        let sh_gate_gpu = stream.alloc_zeros::<u16>(seq_len * inter)?;
        let sh_up_gpu = stream.alloc_zeros::<u16>(seq_len * inter)?;
        let sh_act_gpu = stream.alloc_zeros::<u16>(seq_len * inter)?;
        let sh_out_gpu = stream.alloc_zeros::<u16>(seq_len * d)?;

        for (li, lw) in self.layers.iter().enumerate() {
            let layer_id = lw.layer_id;

            // 1. Engram injection (NVMe/LRU fetch -> GPU FP8/BF16 GEMM -> gated stream inject).
            if let Some(ref eng) = lw.engram {
                let hashes = engram_hashes.as_ref().expect("engram_hashes present")
                    [eng.layer_hash_index]
                    .as_slice();
                let n_cols = hashes.len() / seq_len;
                let e_hd = cfg.engram_head_dim;
                let total_elems = hashes.len() * e_hd;
                let mut rows_bf16_u16 = vec![0u16; total_elems];
                match &eng.table {
                    Dsv41EngramTable::Disk {
                        store,
                        store_layer_idx,
                        ..
                    } => {
                        let mut tmp_bf16 = vec![bf16::ZERO; total_elems];
                        store.fetch_rows_bf16(*store_layer_idx, hashes, &mut tmp_bf16)?;
                        for (dst, &src) in rows_bf16_u16.iter_mut().zip(&tmp_bf16) {
                            *dst = src.to_bits();
                        }
                    }
                    Dsv41EngramTable::InMemory {
                        data,
                        num_rows,
                        head_dim,
                    } => {
                        for (i, &r) in hashes.iter().enumerate() {
                            let row = usize::try_from(r)?;
                            ensure!(row < *num_rows, "synthetic engram row {row} >= {num_rows}");
                            rows_bf16_u16[i * *head_dim..(i + 1) * *head_dim]
                                .copy_from_slice(&data[row * *head_dim..(row + 1) * *head_dim]);
                        }
                    }
                }
                let _ = n_cols;
                let eng_in_gpu = stream.clone_htod(&rows_bf16_u16)?;
                let eng_key_gpu = stream.alloc_zeros::<u16>(seq_len * hc * d)?;
                let eng_val_gpu = stream.alloc_zeros::<u16>(seq_len * d)?;
                self.kernels.launch_linear(
                    stream,
                    &eng.wk,
                    eng_in_gpu.device_ptr(stream).0,
                    eng_key_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                self.kernels.launch_linear(
                    stream,
                    &eng.wv,
                    eng_in_gpu.device_ptr(stream).0,
                    eng_val_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                self.kernels.launch_gated_stream_inject(
                    stream,
                    h_gpu.device_ptr(stream).0,
                    eng_key_gpu.device_ptr(stream).0,
                    eng_val_gpu.device_ptr(stream).0,
                    eng.qk_weight.device_ptr(stream).0,
                    h_next_gpu.device_ptr(stream).0,
                    seq_len,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                    1.0e-6,
                )?;
                std::mem::swap(&mut h_gpu, &mut h_next_gpu);
            }

            // 2. DSpark & DFlash-2 tap captures (h.mean(dim=hc) BEFORE attention).
            let need_dspark_tap =
                capture.capture_dspark_hidden && cfg.dspark_target_layer_ids.contains(&layer_id);
            let dflash_slot = capture
                .dflash_tap_layers
                .iter()
                .position(|&id| id == layer_id);
            if need_dspark_tap || dflash_slot.is_some() {
                let h_host = stream.clone_dtoh(&h_gpu)?;
                let mut mean_h = vec![0.0f32; seq_len * d];
                let inv_hc = 1.0 / (hc as f32);
                for t in 0..seq_len {
                    for c in 0..hc {
                        let src = &h_host[(t * hc + c) * d..(t * hc + c + 1) * d];
                        let dst = &mut mean_h[t * d..(t + 1) * d];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += bf16_bits_to_f32(sv) * inv_hc;
                        }
                    }
                }
                if need_dspark_tap {
                    dspark_per_target.push(mean_h.clone());
                }
                if let Some(slot) = dflash_slot {
                    dflash_taps[slot] = mean_h;
                }
            }

            // 3. Attention sub-block: hc_mixes -> mhc_sinkhorn -> mhc_pre -> attn_norm -> Attn -> mhc_post.
            self.run_hc_mixes_gpu(
                &h_gpu,
                &lw.hc_attn,
                &h_normed_gpu,
                &mixes_bf16_gpu,
                &mut mixes_f32_gpu,
                &attn_pre_gpu,
                &attn_post_gpu,
                &attn_comb_gpu,
                seq_len,
            )?;
            self.kernels.launch_mhc_pre(
                stream,
                h_gpu.device_ptr(stream).0,
                pre_mix_gpu.device_ptr(stream).0,
                pre_collapsed_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )?;
            self.kernels.launch_rmsnorm(
                stream,
                pre_collapsed_gpu.device_ptr(stream).0,
                lw.attn_norm.device_ptr(stream).0,
                x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                seq_len,
            )?;

            let ratio = cfg.compress_ratio(layer_id);
            let is_kv_src = cfg.is_kv_source(layer_id);
            let is_idx_src = cfg.is_index_source(layer_id);
            if is_kv_src {
                active_kv_source_local = Some(li);
            }

            let mut step_topk_for_dfly = if capture.capture_dfly2_target_layers.contains(&layer_id)
            {
                Some(Vec::with_capacity(seq_len))
            } else {
                None
            };

            self.run_layer_attention_gpu(
                &lw.attn,
                layer_id,
                li,
                ratio,
                is_kv_src,
                is_idx_src,
                active_kv_source_local,
                &x_in_gpu,
                &pos_ids_gpu,
                &q_lora_raw_gpu,
                &q_lora_gpu,
                &q_gpu,
                &wkv_raw_gpu,
                &wkv_normed_gpu,
                &attn_o_gpu,
                &mut wo_proj_gpu,
                &sub_out_gpu,
                seq_len,
                start_pos,
                &mut state.layers,
                &mut active_topk_idxs,
                &mut active_candidates,
                if capture.record_rollback_snapshot {
                    Some(&mut win_undo[li])
                } else {
                    None
                },
                if capture.record_rollback_snapshot && is_kv_src && ratio > 1 {
                    Some(&mut comp_states[li])
                } else {
                    None
                },
                step_topk_for_dfly.as_mut(),
            )?;

            if let Some(per_tok) = step_topk_for_dfly {
                if let Some(last) = per_tok.last() {
                    state.dfly2_last_topk_idxs.insert(layer_id, last.clone());
                }
                dfly2_topk_idxs_per_layer.insert(layer_id, per_tok);
            }

            self.kernels.launch_mhc_post(
                stream,
                h_gpu.device_ptr(stream).0,
                sub_out_gpu.device_ptr(stream).0,
                attn_post_gpu.device_ptr(stream).0,
                attn_comb_gpu.device_ptr(stream).0,
                h_next_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )?;
            std::mem::swap(&mut h_gpu, &mut h_next_gpu);

            // 4. FFN/MoE sub-block: hc_mixes -> mhc_pre(attn_pre) -> ffn_norm -> MoE -> mhc_post.
            self.run_hc_mixes_gpu(
                &h_gpu,
                &lw.hc_ffn,
                &h_normed_gpu,
                &mixes_bf16_gpu,
                &mut mixes_f32_gpu,
                &ffn_pre_gpu,
                &ffn_post_gpu,
                &ffn_comb_gpu,
                seq_len,
            )?;
            self.kernels.launch_mhc_pre(
                stream,
                h_gpu.device_ptr(stream).0,
                attn_pre_gpu.device_ptr(stream).0,
                pre_collapsed_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )?;
            self.kernels.launch_rmsnorm(
                stream,
                pre_collapsed_gpu.device_ptr(stream).0,
                lw.ffn_norm.device_ptr(stream).0,
                x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                seq_len,
            )?;

            let (_, topk_exp) = cfg.moe_counts_for_layer(layer_id);
            self.run_layer_moe_gpu(
                li,
                &lw.ffn,
                &x_in_gpu,
                &router_logits_bf16_gpu,
                &mut router_logits_f32_gpu,
                &topk_ids_gpu,
                &topk_weights_gpu,
                &mut expert_hidden_gpu,
                &sh_gate_gpu,
                &sh_up_gpu,
                &sh_act_gpu,
                &sh_out_gpu,
                &sub_out_gpu,
                seq_len,
                topk_exp,
            )?;

            self.kernels.launch_mhc_post(
                stream,
                h_gpu.device_ptr(stream).0,
                sub_out_gpu.device_ptr(stream).0,
                ffn_post_gpu.device_ptr(stream).0,
                ffn_comb_gpu.device_ptr(stream).0,
                h_next_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )?;
            std::mem::swap(&mut h_gpu, &mut h_next_gpu);
            std::mem::swap(&mut pre_mix_gpu, &mut ffn_pre_gpu);
        }

        // Final collapse + final RMSNorm + LM head on the last stage.
        let (logits, final_norm_hidden, final_norm_history) = if is_last {
            let norm_w = self
                .final_norm
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing final_norm"))?;
            let head_w = self
                .head
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("last stage missing head"))?;
            self.kernels.launch_mhc_pre(
                stream,
                h_gpu.device_ptr(stream).0,
                pre_mix_gpu.device_ptr(stream).0,
                pre_collapsed_gpu.device_ptr(stream).0,
                seq_len,
                hc,
                d,
            )?;
            self.kernels.launch_rmsnorm(
                stream,
                pre_collapsed_gpu.device_ptr(stream).0,
                norm_w.device_ptr(stream).0,
                x_in_gpu.device_ptr(stream).0,
                cfg.rms_norm_eps,
                d,
                seq_len,
            )?;
            let fn_bf16_host = stream.clone_dtoh(&x_in_gpu)?;
            let fn_all = bf16_bits_slice_to_f32(&fn_bf16_host);
            let fn_hist = if capture.record_rollback_snapshot {
                (0..seq_len)
                    .map(|t| fn_all[t * d..(t + 1) * d].to_vec())
                    .collect()
            } else {
                Vec::new()
            };
            state.dfly2_last_final_norm_hidden = fn_all[(seq_len - 1) * d..seq_len * d].to_vec();

            let vocab = cfg.vocab_size;
            let logits_vec = if capture.full_logits {
                let logits_gpu = stream.alloc_zeros::<u16>(seq_len * vocab)?;
                self.kernels.launch_linear(
                    stream,
                    head_w,
                    x_in_gpu.device_ptr(stream).0,
                    logits_gpu.device_ptr(stream).0,
                    seq_len,
                )?;
                let raw = stream.clone_dtoh(&logits_gpu)?;
                bf16_bits_slice_to_f32(&raw)
            } else {
                let logits_gpu = stream.alloc_zeros::<u16>(vocab)?;
                let last_row_ptr =
                    x_in_gpu.device_ptr(stream).0 + ((seq_len - 1) * d * size_of::<u16>()) as u64;
                self.kernels.launch_linear(
                    stream,
                    head_w,
                    last_row_ptr,
                    logits_gpu.device_ptr(stream).0,
                    1,
                )?;
                let raw = stream.clone_dtoh(&logits_gpu)?;
                bf16_bits_slice_to_f32(&raw)
            };
            (Some(logits_vec), Some(fn_all), fn_hist)
        } else {
            (None, None, Vec::new())
        };

        // Concatenate DSpark target layer taps along dim: [seq_len, n_targets * d].
        let dspark_main_hidden = if dspark_per_target.is_empty() {
            None
        } else {
            let nt = dspark_per_target.len();
            let mut cat = vec![0.0f32; seq_len * nt * d];
            for t in 0..seq_len {
                for (ti, buf) in dspark_per_target.iter().enumerate() {
                    cat[(t * nt + ti) * d..(t * nt + ti + 1) * d]
                        .copy_from_slice(&buf[t * d..(t + 1) * d]);
                }
            }
            Some(cat)
        };

        // Download stage boundary `(h, pre_mix)` only when needed (non-last stage or caller inspects).
        let boundary = if is_last {
            Dsv41StageBoundary {
                h: Vec::new(),
                pre_mix: Vec::new(),
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        } else {
            let h_out_bf16 = stream.clone_dtoh(&h_gpu)?;
            let pm_out = stream.clone_dtoh(&pre_mix_gpu)?;
            Dsv41StageBoundary {
                h: bf16_bits_slice_to_f32(&h_out_bf16),
                pre_mix: pm_out,
                seq_len,
                hc_mult: hc,
                dim: d,
            }
        };

        state.seq_len = start_pos + seq_len;
        state.last_snapshot = if capture.record_rollback_snapshot {
            Some(GpuCacheSnapshot {
                start_pos,
                end_pos: state.seq_len,
                win_undo,
                comp_states,
                prev_dfly2_topk_idxs,
                prev_final_norm_hidden,
                dfly2_topk_history: dfly2_topk_idxs_per_layer.clone(),
                final_norm_history,
            })
        } else {
            None
        };

        Ok(Dsv41StageOutput {
            boundary,
            logits,
            final_norm_hidden,
            dspark_main_hidden,
            dflash_taps,
            dfly2_topk_idxs_per_layer,
        })
    }

    /// Convenience wrapper for full-model CUDA forward (`stage_start == 0`, `stage_end == n_layers`).
    pub fn forward_tokens_cuda(
        &self,
        state: &mut Dsv41CudaState,
        input_ids: &[u32],
        start_pos: usize,
        capture: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StepOutput> {
        self.forward_stage_cuda(state, Some(input_ids), None, start_pos, capture)
    }

    /// Builds the zero-KV-cache target context snapshot consumed by DFly-2 from GPU `state`.
    pub fn build_dfly2_target_state(
        &self,
        state: &Dsv41CudaState,
        target_kv_layers: &[usize],
        target_index_layers: &[usize],
    ) -> Result<Dsv41Dfly2TargetState> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let hd = cfg.head_dim;
        ensure!(
            target_kv_layers.len() == target_index_layers.len(),
            "target_kv_layers len ({}) != target_index_layers len ({})",
            target_kv_layers.len(),
            target_index_layers.len()
        );
        let mut layer_contexts = Vec::with_capacity(target_kv_layers.len());
        for (&kv_layer, &idx_layer) in target_kv_layers.iter().zip(target_index_layers) {
            ensure!(
                kv_layer >= state.stage_start && kv_layer < state.stage_end,
                "DFly-2 target_kv_layer {kv_layer} outside stage [{}..{})",
                state.stage_start,
                state.stage_end
            );
            let local_kv = kv_layer - state.stage_start;
            let ls = &state.layers[local_kv];
            let win = ls.window_size;
            let win_len = state.seq_len.min(win);
            let win_bf16 = stream.clone_dtoh(&ls.window_kv_gpu)?;

            let mut keys = Vec::new();
            let mut num_keys = 0usize;
            if state.seq_len <= win {
                for slot in 0..win_len {
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            } else {
                let oldest = state.seq_len % win;
                for off in 0..win {
                    let slot = (oldest + off) % win;
                    for &b in &win_bf16[slot * hd..(slot + 1) * hd] {
                        keys.push(bf16_bits_to_f32(b));
                    }
                    num_keys += 1;
                }
            }

            if let Some(kv_src_id) = cfg.kv_source_for_layer(kv_layer)
                && let Some(idxs) = state.dfly2_last_topk_idxs.get(&idx_layer)
            {
                let src_local = kv_src_id - state.stage_start;
                let src_ls = &state.layers[src_local];
                let comp_len = src_ls.compress_len;
                for &idx_u32 in idxs {
                    let idx = idx_u32 as usize;
                    if idx < comp_len {
                        let row_bf16 = stream
                            .clone_dtoh(&src_ls.compress_kv_gpu.slice(idx * hd..(idx + 1) * hd))?;
                        for b in row_bf16 {
                            keys.push(bf16_bits_to_f32(b));
                        }
                        num_keys += 1;
                    }
                }
            }

            layer_contexts.push(Dfly2TargetLayerContext {
                keys,
                num_keys,
                head_dim: hd,
            });
        }
        Ok(Dsv41Dfly2TargetState {
            last_final_norm_hidden: state.dfly2_last_final_norm_hidden.clone(),
            layer_contexts,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "mHC GPU sub-step helper")]
    fn run_hc_mixes_gpu(
        &self,
        h_gpu: &CudaSlice<u16>,
        hc_w: &GpuHcWeights,
        h_normed_gpu: &CudaSlice<u16>,
        mixes_bf16_gpu: &CudaSlice<u16>,
        mixes_f32_gpu: &mut CudaSlice<f32>,
        pre_out: &CudaSlice<f32>,
        post_out: &CudaSlice<f32>,
        comb_out: &CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let hc = cfg.hc_mult;
        let hc_dim = hc * cfg.hidden_size;
        let mix_hc = (2 + hc) * hc;

        self.kernels.launch_rmsnorm(
            stream,
            h_gpu.device_ptr(stream).0,
            self.ones_hc_dim.device_ptr(stream).0,
            h_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            hc_dim,
            seq_len,
        )?;
        self.kernels.launch_linear(
            stream,
            &hc_w.fn_w_bf16,
            h_normed_gpu.device_ptr(stream).0,
            mixes_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        let raw_bf16 = stream.clone_dtoh(&mixes_bf16_gpu.slice(0..seq_len * mix_hc))?;
        let raw_f32 = bf16_bits_slice_to_f32(&raw_bf16);
        stream.memcpy_htod(&raw_f32, &mut mixes_f32_gpu.slice_mut(0..seq_len * mix_hc))?;

        self.kernels.launch_mhc_sinkhorn(
            stream,
            mixes_f32_gpu.device_ptr(stream).0,
            hc_w.scale.device_ptr(stream).0,
            hc_w.base.device_ptr(stream).0,
            pre_out.device_ptr(stream).0,
            post_out.device_ptr(stream).0,
            comb_out.device_ptr(stream).0,
            seq_len,
            hc,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "GPU attention sub-block: Q/SWA/Compressor/Indexer/SparseAttn/InverseRoPE/GroupedWoA/WoB"
    )]
    fn run_layer_attention_gpu(
        &self,
        attn: &GpuAttentionWeights,
        layer_id: usize,
        li: usize,
        ratio: usize,
        is_kv_src: bool,
        is_idx_src: bool,
        active_kv_source_local: Option<usize>,
        x_in_gpu: &CudaSlice<u16>,
        pos_ids_gpu: &CudaSlice<u32>,
        q_lora_raw_gpu: &CudaSlice<u16>,
        q_lora_gpu: &CudaSlice<u16>,
        q_gpu: &CudaSlice<u16>,
        wkv_raw_gpu: &CudaSlice<u16>,
        wkv_normed_gpu: &CudaSlice<u16>,
        attn_o_gpu: &CudaSlice<u16>,
        wo_proj_gpu: &mut CudaSlice<u16>,
        sub_out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        start_pos: usize,
        layer_states: &mut [GpuLayerKvState],
        active_topk_idxs: &mut [Vec<usize>],
        active_candidates: &mut [Vec<bool>],
        mut win_undo: Option<&mut Vec<(usize, Vec<u16>)>>,
        mut comp_undo: Option<&mut Vec<(Vec<f32>, Vec<f32>)>>,
        mut dfly2_topk_out: Option<&mut Vec<Vec<u32>>>,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let scale = 1.0 / (hd as f32).sqrt();

        let (cos_ptr, sin_ptr) = if ratio > 0 {
            let guard = self.compress_rope.lock().expect("compress_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        } else {
            let guard = self.swa_rope.lock().expect("swa_rope lock");
            (
                guard.cos.device_ptr(stream).0,
                guard.sin.device_ptr(stream).0,
            )
        };

        let is_cand_src = cfg.candidate_source_layer_id == Some(layer_id);
        let uses_cands = cfg
            .candidate_source_layer_id
            .is_some_and(|src| src < layer_id);

        // 1. Query: wq_a -> q_norm -> wq_b -> RoPE.
        self.kernels.launch_linear(
            stream,
            &attn.wq_a,
            x_in_gpu.device_ptr(stream).0,
            q_lora_raw_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_rmsnorm(
            stream,
            q_lora_raw_gpu.device_ptr(stream).0,
            attn.q_norm.device_ptr(stream).0,
            q_lora_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            qr_dim,
            seq_len,
        )?;
        self.kernels.launch_linear(
            stream,
            &attn.wq_b,
            q_lora_gpu.device_ptr(stream).0,
            q_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_rope_partial(
            stream,
            q_gpu.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            false,
        )?;

        // 2. SWA KV: wkv -> kv_norm -> RoPE -> incremental ring write.
        self.kernels.launch_linear(
            stream,
            &attn.wkv,
            x_in_gpu.device_ptr(stream).0,
            wkv_raw_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_rmsnorm(
            stream,
            wkv_raw_gpu.device_ptr(stream).0,
            attn.kv_norm.device_ptr(stream).0,
            wkv_normed_gpu.device_ptr(stream).0,
            cfg.rms_norm_eps,
            hd,
            seq_len,
        )?;
        self.kernels.launch_rope_partial(
            stream,
            wkv_normed_gpu.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            1,
            hd,
            rope_dim,
            false,
        )?;

        // Note: when seq_len > 1 and start_pos + seq_len > win, earlier tokens must attend to
        // their own causal window slots. Capture the pre-batch ring if wrapped without undo log.
        let ring_wrapped_in_batch = seq_len > 1 && (start_pos + seq_len) > win;
        let pre_batch_win = if ring_wrapped_in_batch && win_undo.is_none() {
            Some(stream.clone_dtoh(&layer_states[li].window_kv_gpu)?)
        } else {
            None
        };
        for t in 0..seq_len {
            let pos = start_pos + t;
            let slot = pos % win;
            if let Some(ref mut undo) = win_undo {
                let prev = stream.clone_dtoh(
                    &layer_states[li]
                        .window_kv_gpu
                        .slice(slot * hd..(slot + 1) * hd),
                )?;
                undo.push((slot, prev));
            }
            stream.memcpy_dtod(
                &wkv_normed_gpu.slice(t * hd..(t + 1) * hd),
                &mut layer_states[li]
                    .window_kv_gpu
                    .slice_mut(slot * hd..(slot + 1) * hd),
            )?;
        }

        // 3. Compressor + Indexer (when compress_ratio > 0).
        if ratio > 0 {
            let mut new_latents_gpu: Option<CudaSlice<u16>> = None;
            let mut new_comp_pos_ids: Vec<u32> = Vec::new();

            if is_kv_src {
                let comp = attn.compressor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("kv source layer {layer_id} missing compressor")
                })?;
                if ratio == 1 {
                    let comp_raw = stream.alloc_zeros::<u16>(seq_len * hd)?;
                    let comp_normed = stream.alloc_zeros::<u16>(seq_len * hd)?;
                    self.kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        x_in_gpu.device_ptr(stream).0,
                        comp_raw.device_ptr(stream).0,
                        seq_len,
                    )?;
                    self.kernels.launch_rmsnorm(
                        stream,
                        comp_raw.device_ptr(stream).0,
                        comp.norm_bf16.device_ptr(stream).0,
                        comp_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        hd,
                        seq_len,
                    )?;
                    for t in 0..seq_len {
                        new_comp_pos_ids.push((start_pos + t) as u32);
                    }
                    new_latents_gpu = Some(comp_normed);
                } else {
                    let wgate = comp
                        .wgate
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("r>1 compressor missing wgate"))?;
                    let comp_kv_all = stream.alloc_zeros::<u16>(seq_len * hd)?;
                    let comp_sc_all = stream.alloc_zeros::<u16>(seq_len * hd)?;
                    self.kernels.launch_linear(
                        stream,
                        &comp.wkv,
                        x_in_gpu.device_ptr(stream).0,
                        comp_kv_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    self.kernels.launch_linear(
                        stream,
                        wgate,
                        x_in_gpu.device_ptr(stream).0,
                        comp_sc_all.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let kv_h = bf16_bits_slice_to_f32(&stream.clone_dtoh(&comp_kv_all)?);
                    let sc_h = bf16_bits_slice_to_f32(&stream.clone_dtoh(&comp_sc_all)?);
                    let mut pooled_bf16: Vec<u16> = Vec::new();
                    let mut pooled = vec![0.0f32; hd];
                    let mut normed = vec![0.0f32; hd];
                    let ls = &mut layer_states[li];
                    for t in 0..seq_len {
                        let pos = start_pos + t;
                        let c_slot = pos % ratio;
                        ls.comp_kv_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&kv_h[t * hd..(t + 1) * hd]);
                        ls.comp_score_state[c_slot * hd..(c_slot + 1) * hd]
                            .copy_from_slice(&sc_h[t * hd..(t + 1) * hd]);
                        if (pos + 1).is_multiple_of(ratio) {
                            for j in 0..hd {
                                let mut m = f32::NEG_INFINITY;
                                for s in 0..ratio {
                                    m = m.max(ls.comp_score_state[s * hd + j]);
                                }
                                let mut sum = 0.0f32;
                                let mut val = 0.0f32;
                                for s in 0..ratio {
                                    let e = (ls.comp_score_state[s * hd + j] - m).exp();
                                    sum += e;
                                    val += e * ls.comp_kv_state[s * hd + j];
                                }
                                pooled[j] = val / sum;
                            }
                            rms_norm_f32(&pooled, &comp.norm_f32, cfg.rms_norm_eps, &mut normed);
                            for &v in &normed {
                                pooled_bf16.push(bf16::from_f32(v).to_bits());
                            }
                            new_comp_pos_ids.push((pos + 1 - ratio) as u32);
                        }
                        if let Some(ref mut cundo) = comp_undo {
                            cundo.push((ls.comp_kv_state.clone(), ls.comp_score_state.clone()));
                        }
                    }
                    if !new_comp_pos_ids.is_empty() {
                        new_latents_gpu = Some(stream.clone_htod(&pooled_bf16)?);
                    }
                }
            }

            let kv_src_local = active_kv_source_local.ok_or_else(|| {
                anyhow::anyhow!(
                    "layer {layer_id} has compress_ratio={ratio} without active KV source in stage"
                )
            })?;

            // Indexer runs BEFORE RoPE mutates `new_latents_gpu`.
            if is_idx_src {
                let indexer = attn.indexer.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("index source layer {layer_id} missing indexer")
                })?;
                let idx_hd = cfg.index_head_dim;
                let idx_nh = cfg.index_n_heads;

                if indexer.owns_k
                    && let Some(ref latents_gpu) = new_latents_gpu
                {
                    let n_new = new_comp_pos_ids.len();
                    let wk = indexer.wk.as_ref().expect("indexer owns wk");
                    let kn = indexer.k_norm_bf16.as_ref().expect("indexer owns k_norm");
                    let k_raw = stream.alloc_zeros::<u16>(n_new * idx_hd)?;
                    let k_normed = stream.alloc_zeros::<u16>(n_new * idx_hd)?;
                    self.kernels.launch_linear(
                        stream,
                        wk,
                        latents_gpu.device_ptr(stream).0,
                        k_raw.device_ptr(stream).0,
                        n_new,
                    )?;
                    self.kernels.launch_rmsnorm(
                        stream,
                        k_raw.device_ptr(stream).0,
                        kn.device_ptr(stream).0,
                        k_normed.device_ptr(stream).0,
                        cfg.rms_norm_eps,
                        idx_hd,
                        n_new,
                    )?;
                    let cpos_gpu = stream.clone_htod(&new_comp_pos_ids)?;
                    self.kernels.launch_rope_partial(
                        stream,
                        k_normed.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        cpos_gpu.device_ptr(stream).0,
                        n_new,
                        1,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    let old_len = layer_states[kv_src_local].index_k_len;
                    layer_states[kv_src_local].ensure_index_k_cap(stream, old_len + n_new)?;
                    stream.memcpy_dtod(
                        &k_normed,
                        &mut layer_states[kv_src_local]
                            .index_k_gpu
                            .slice_mut(old_len * idx_hd..(old_len + n_new) * idx_hd),
                    )?;
                    layer_states[kv_src_local].index_k_len = old_len + n_new;
                }

                let comp_len_max = layer_states[kv_src_local].index_k_len;
                if comp_len_max == 0 {
                    for t in 0..seq_len {
                        active_topk_idxs[t].clear();
                        if is_cand_src {
                            active_candidates[t].clear();
                        }
                    }
                } else {
                    let iq_gpu = stream.alloc_zeros::<u16>(seq_len * idx_nh * idx_hd)?;
                    self.kernels.launch_linear(
                        stream,
                        &indexer.wq_b,
                        q_lora_gpu.device_ptr(stream).0,
                        iq_gpu.device_ptr(stream).0,
                        seq_len,
                    )?;
                    self.kernels.launch_rope_partial(
                        stream,
                        iq_gpu.device_ptr(stream).0,
                        cos_ptr,
                        sin_ptr,
                        pos_ids_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        rope_dim,
                        false,
                    )?;
                    let iw_bf16_gpu = stream.alloc_zeros::<u16>(seq_len * idx_nh)?;
                    self.kernels.launch_linear(
                        stream,
                        &indexer.weights_proj,
                        x_in_gpu.device_ptr(stream).0,
                        iw_bf16_gpu.device_ptr(stream).0,
                        seq_len,
                    )?;
                    let iw_scale = 1.0 / ((idx_hd as f32).sqrt() * (idx_nh as f32).sqrt());
                    let iw_f32: Vec<f32> = stream
                        .clone_dtoh(&iw_bf16_gpu)?
                        .into_iter()
                        .map(|b| bf16_bits_to_f32(b) * iw_scale)
                        .collect();
                    let iw_f32_gpu = stream.clone_htod(&iw_f32)?;

                    let scores_gpu = stream.alloc_zeros::<f32>(seq_len * comp_len_max)?;
                    self.kernels.launch_indexer_score(
                        stream,
                        iq_gpu.device_ptr(stream).0,
                        layer_states[kv_src_local].index_k_gpu.device_ptr(stream).0,
                        iw_f32_gpu.device_ptr(stream).0,
                        scores_gpu.device_ptr(stream).0,
                        seq_len,
                        idx_nh,
                        idx_hd,
                        comp_len_max,
                    )?;
                    let scores_host = stream.clone_dtoh(&scores_gpu)?;

                    for t in 0..seq_len {
                        let pos = start_pos + t;
                        let comp_len_t = (pos + 1) / ratio;
                        if comp_len_t == 0 {
                            active_topk_idxs[t].clear();
                            if is_cand_src {
                                active_candidates[t].clear();
                            }
                            continue;
                        }
                        let row_scores =
                            &scores_host[t * comp_len_max..t * comp_len_max + comp_len_t];
                        let mut masked_scores = row_scores.to_vec();
                        if is_cand_src {
                            active_candidates[t] = select_candidate_blocks(
                                &masked_scores,
                                comp_len_t,
                                cfg.candidate_topk_blocks,
                                cfg.candidate_block_size,
                            );
                        } else if uses_cands {
                            let cands = &active_candidates[t];
                            for (j, sc) in masked_scores.iter_mut().enumerate().take(comp_len_t) {
                                if !cands.get(j).copied().unwrap_or(false) {
                                    *sc = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let mut ranked: Vec<(usize, f32)> = masked_scores
                            .iter()
                            .copied()
                            .enumerate()
                            .filter(|&(_, s)| s.is_finite())
                            .collect();
                        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let keep = cfg.index_topk.min(ranked.len());
                        let mut picks: Vec<usize> =
                            ranked[..keep].iter().map(|&(idx, _)| idx).collect();
                        picks.sort_unstable();
                        active_topk_idxs[t] = picks;
                    }
                }
            }

            // Append RoPE'd compressed latents into `compress_kv_gpu`.
            if let Some(latents_gpu) = new_latents_gpu {
                let n_new = new_comp_pos_ids.len();
                let cpos_gpu = stream.clone_htod(&new_comp_pos_ids)?;
                self.kernels.launch_rope_partial(
                    stream,
                    latents_gpu.device_ptr(stream).0,
                    cos_ptr,
                    sin_ptr,
                    cpos_gpu.device_ptr(stream).0,
                    n_new,
                    1,
                    hd,
                    rope_dim,
                    false,
                )?;
                let old_len = layer_states[kv_src_local].compress_len;
                layer_states[kv_src_local].ensure_compress_cap(stream, old_len + n_new)?;
                stream.memcpy_dtod(
                    &latents_gpu,
                    &mut layer_states[kv_src_local]
                        .compress_kv_gpu
                        .slice_mut(old_len * hd..(old_len + n_new) * hd),
                )?;
                layer_states[kv_src_local].compress_len = old_len + n_new;
            }
        }

        // Record DFly-2 topk_idxs for this token batch if requested.
        if let Some(ref mut out_list) = dfly2_topk_out {
            for topk_row in active_topk_idxs.iter().take(seq_len) {
                if ratio > 0 {
                    out_list.push(topk_row.iter().map(|&i| i as u32).collect());
                } else {
                    out_list.push(Vec::new());
                }
            }
        }

        // 4. Sparse Shared-KV Attention (`laminar_sparse_kv_attn_sink_bf16`).
        //    Handles exact causal windowing when `seq_len > 1` and `start_pos + seq_len > win`
        //    by launching per-token if the SWA ring wrapped within the batch, otherwise one fused
        //    batched kernel launch!
        if ring_wrapped_in_batch {
            // SWA ring wrapped inside a multi-token prefill/verify batch: reconstruct each token's
            // exact causal ring snapshot and run `laminar_sparse_kv_attn_sink_bf16` per token.
            let wkv_batch = stream.clone_dtoh(wkv_normed_gpu)?;
            let win_cur = if let Some(pre) = pre_batch_win {
                pre
            } else {
                let mut cur = stream.clone_dtoh(&layer_states[li].window_kv_gpu)?;
                if let Some(ref undo) = win_undo {
                    for t in (0..seq_len).rev() {
                        let (slot, ref prev) = undo[t];
                        cur[slot * hd..(slot + 1) * hd].copy_from_slice(prev);
                    }
                }
                cur
            };
            let mut win_step_gpu = stream.clone_htod(&win_cur)?;
            for t in 0..seq_len {
                let pos = start_pos + t;
                let slot = pos % win;
                let row = &wkv_batch[t * hd..(t + 1) * hd];
                stream.memcpy_htod(row, &mut win_step_gpu.slice_mut(slot * hd..(slot + 1) * hd))?;

                let valid = (pos + 1).min(win);
                let q_t_ptr = q_gpu.device_ptr(stream).0 + (t * nh * hd * size_of::<u16>()) as u64;
                let o_t_ptr =
                    attn_o_gpu.device_ptr(stream).0 + (t * nh * hd * size_of::<u16>()) as u64;

                if ratio == 0 {
                    let idxs: Vec<i32> = (0..valid).map(to_i32).collect();
                    let idxs_gpu = stream.clone_htod(&idxs)?;
                    self.kernels.launch_sparse_kv_attn_sink(
                        stream,
                        q_t_ptr,
                        win_step_gpu.device_ptr(stream).0,
                        idxs_gpu.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        o_t_ptr,
                        1,
                        nh,
                        hd,
                        valid,
                        valid.max(1),
                        scale,
                    )?;
                } else {
                    let kv_src_local = active_kv_source_local.expect("kv source active");
                    let n_sel = active_topk_idxs[t].len();
                    let kv_len_t = valid + n_sel;
                    let mut stage = stream.alloc_zeros::<u16>(kv_len_t.max(1) * hd)?;
                    stream.memcpy_dtod(
                        &win_step_gpu.slice(0..valid * hd),
                        &mut stage.slice_mut(0..valid * hd),
                    )?;
                    for (ci, &c_idx) in active_topk_idxs[t].iter().enumerate() {
                        let dst_r = valid + ci;
                        stream.memcpy_dtod(
                            &layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice(c_idx * hd..(c_idx + 1) * hd),
                            &mut stage.slice_mut(dst_r * hd..(dst_r + 1) * hd),
                        )?;
                    }
                    let idxs: Vec<i32> = (0..kv_len_t).map(to_i32).collect();
                    let idxs_gpu = stream.clone_htod(&idxs)?;
                    self.kernels.launch_sparse_kv_attn_sink(
                        stream,
                        q_t_ptr,
                        stage.device_ptr(stream).0,
                        idxs_gpu.device_ptr(stream).0,
                        attn.attn_sink.device_ptr(stream).0,
                        o_t_ptr,
                        1,
                        nh,
                        hd,
                        kv_len_t,
                        kv_len_t.max(1),
                        scale,
                    )?;
                }
            }
        } else {
            let win_valid_max = (start_pos + seq_len).min(win);
            if ratio == 0 {
                let max_k = win_valid_max.max(1);
                let mut idxs = vec![-1i32; seq_len * max_k];
                for t in 0..seq_len {
                    let pos = start_pos + t;
                    let valid = (pos + 1).min(win);
                    for s in 0..valid {
                        idxs[t * max_k + s] = to_i32(s);
                    }
                }
                let idxs_gpu = stream.clone_htod(&idxs)?;
                self.kernels.launch_sparse_kv_attn_sink(
                    stream,
                    q_gpu.device_ptr(stream).0,
                    layer_states[li].window_kv_gpu.device_ptr(stream).0,
                    idxs_gpu.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    attn_o_gpu.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    win_valid_max,
                    max_k,
                    scale,
                )?;
            } else {
                let kv_src_local = active_kv_source_local.expect("kv source active");
                let comp_len_total = layer_states[kv_src_local].compress_len;
                let max_comp_sel = active_topk_idxs
                    .iter()
                    .take(seq_len)
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0);
                let max_k = (win_valid_max + max_comp_sel).max(1);

                let (kv_stage_gpu, kv_len_stage, idxs_host) = if comp_len_total <= 8192 {
                    let kv_len_s = win_valid_max + comp_len_total;
                    let mut stage = stream.alloc_zeros::<u16>(kv_len_s.max(1) * hd)?;
                    if win_valid_max > 0 {
                        stream.memcpy_dtod(
                            &layer_states[li].window_kv_gpu.slice(0..win_valid_max * hd),
                            &mut stage.slice_mut(0..win_valid_max * hd),
                        )?;
                    }
                    if comp_len_total > 0 {
                        stream.memcpy_dtod(
                            &layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice(0..comp_len_total * hd),
                            &mut stage.slice_mut(win_valid_max * hd..kv_len_s * hd),
                        )?;
                    }
                    let mut idxs = vec![-1i32; seq_len * max_k];
                    for t in 0..seq_len {
                        let valid = (start_pos + t + 1).min(win);
                        for s in 0..valid {
                            idxs[t * max_k + s] = to_i32(s);
                        }
                        for (ci, &c_idx) in active_topk_idxs[t].iter().enumerate() {
                            idxs[t * max_k + valid + ci] = to_i32(win_valid_max + c_idx);
                        }
                    }
                    (stage, kv_len_s, idxs)
                } else {
                    // Long-context gather: pack only the unique selected compressed rows.
                    let mut unique_map: HashMap<usize, usize> = HashMap::new();
                    let mut unique_list: Vec<usize> = Vec::new();
                    for topk_row in active_topk_idxs.iter().take(seq_len) {
                        for &c_idx in topk_row {
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                unique_map.entry(c_idx)
                            {
                                let mapped = win_valid_max + unique_list.len();
                                e.insert(mapped);
                                unique_list.push(c_idx);
                            }
                        }
                    }
                    let kv_len_s = win_valid_max + unique_list.len();
                    let mut stage = stream.alloc_zeros::<u16>(kv_len_s.max(1) * hd)?;
                    if win_valid_max > 0 {
                        stream.memcpy_dtod(
                            &layer_states[li].window_kv_gpu.slice(0..win_valid_max * hd),
                            &mut stage.slice_mut(0..win_valid_max * hd),
                        )?;
                    }
                    for (ui, &c_idx) in unique_list.iter().enumerate() {
                        let dst_row = win_valid_max + ui;
                        stream.memcpy_dtod(
                            &layer_states[kv_src_local]
                                .compress_kv_gpu
                                .slice(c_idx * hd..(c_idx + 1) * hd),
                            &mut stage.slice_mut(dst_row * hd..(dst_row + 1) * hd),
                        )?;
                    }
                    let mut idxs = vec![-1i32; seq_len * max_k];
                    for t in 0..seq_len {
                        let valid = (start_pos + t + 1).min(win);
                        for s in 0..valid {
                            idxs[t * max_k + s] = to_i32(s);
                        }
                        for (ci, &c_idx) in active_topk_idxs[t].iter().enumerate() {
                            idxs[t * max_k + valid + ci] = to_i32(unique_map[&c_idx]);
                        }
                    }
                    (stage, kv_len_s, idxs)
                };

                let idxs_gpu = stream.clone_htod(&idxs_host)?;
                self.kernels.launch_sparse_kv_attn_sink(
                    stream,
                    q_gpu.device_ptr(stream).0,
                    kv_stage_gpu.device_ptr(stream).0,
                    idxs_gpu.device_ptr(stream).0,
                    attn.attn_sink.device_ptr(stream).0,
                    attn_o_gpu.device_ptr(stream).0,
                    seq_len,
                    nh,
                    hd,
                    kv_len_stage,
                    max_k,
                    scale,
                )?;
            }
        }

        // 5. Inverse RoPE on `attn_o` + Grouped `wo_a` + `wo_b`.
        self.kernels.launch_rope_partial(
            stream,
            attn_o_gpu.device_ptr(stream).0,
            cos_ptr,
            sin_ptr,
            pos_ids_gpu.device_ptr(stream).0,
            seq_len,
            nh,
            hd,
            rope_dim,
            true,
        )?;

        let n_groups = cfg.o_groups;
        let o_rank = cfg.o_lora_rank;
        let group_in = (nh / n_groups) * hd;
        if seq_len == 1 {
            let o_base = attn_o_gpu.device_ptr(stream).0;
            let p_base = wo_proj_gpu.device_ptr(stream).0;
            for (g, wg) in attn.wo_a_groups.iter().enumerate() {
                self.kernels.launch_linear(
                    stream,
                    wg,
                    o_base + (g * group_in * size_of::<u16>()) as u64,
                    p_base + (g * o_rank * size_of::<u16>()) as u64,
                    1,
                )?;
            }
        } else {
            let mut g_in_buf = stream.alloc_zeros::<u16>(seq_len * group_in)?;
            let g_out_buf = stream.alloc_zeros::<u16>(seq_len * o_rank)?;
            let total_proj = n_groups * o_rank;
            for (g, wg) in attn.wo_a_groups.iter().enumerate() {
                for t in 0..seq_len {
                    let src_off = t * nh * hd + g * group_in;
                    stream.memcpy_dtod(
                        &attn_o_gpu.slice(src_off..src_off + group_in),
                        &mut g_in_buf.slice_mut(t * group_in..(t + 1) * group_in),
                    )?;
                }
                self.kernels.launch_linear(
                    stream,
                    wg,
                    g_in_buf.device_ptr(stream).0,
                    g_out_buf.device_ptr(stream).0,
                    seq_len,
                )?;
                for t in 0..seq_len {
                    let dst_off = t * total_proj + g * o_rank;
                    stream.memcpy_dtod(
                        &g_out_buf.slice(t * o_rank..(t + 1) * o_rank),
                        &mut wo_proj_gpu.slice_mut(dst_off..dst_off + o_rank),
                    )?;
                }
            }
        }

        self.kernels.launch_linear(
            stream,
            &attn.wo_b,
            wo_proj_gpu.device_ptr(stream).0,
            sub_out_gpu.device_ptr(stream).0,
            seq_len,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "GPU MoE router + routed experts (BF16/NVFP4-PE/MXFP4/AbsVQ) + shared expert + residual add"
    )]
    fn run_layer_moe_gpu(
        &self,
        local_li: usize,
        moe: &GpuMoeWeights,
        x_in_gpu: &CudaSlice<u16>,
        router_logits_bf16_gpu: &CudaSlice<u16>,
        router_logits_f32_gpu: &mut CudaSlice<f32>,
        topk_ids_gpu: &CudaSlice<u32>,
        topk_weights_gpu: &CudaSlice<f32>,
        expert_hidden_gpu: &mut CudaSlice<u16>,
        sh_gate_gpu: &CudaSlice<u16>,
        sh_up_gpu: &CudaSlice<u16>,
        sh_act_gpu: &CudaSlice<u16>,
        sh_out_gpu: &CudaSlice<u16>,
        out_gpu: &CudaSlice<u16>,
        seq_len: usize,
        topk_exp: usize,
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let stream = self.gpu.stream();
        let d = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let n_exp = moe.gate_weight.out_dim();
        let top_n = topk_exp.min(n_exp);

        // 1. Router GEMM + temperature scaling -> laminar_moe_router_group_topk.
        self.kernels.launch_linear(
            stream,
            &moe.gate_weight,
            x_in_gpu.device_ptr(stream).0,
            router_logits_bf16_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        let inv_t = 1.0 / cfg.gate_temp.max(1.0e-6);
        let logits_f32: Vec<f32> = stream
            .clone_dtoh(&router_logits_bf16_gpu.slice(0..seq_len * n_exp))?
            .into_iter()
            .map(|b| bf16_bits_to_f32(b) * inv_t)
            .collect();
        stream.memcpy_htod(
            &logits_f32,
            &mut router_logits_f32_gpu.slice_mut(0..seq_len * n_exp),
        )?;

        self.kernels.launch_moe_router_group_topk(
            stream,
            router_logits_f32_gpu.device_ptr(stream).0,
            moe.gate_bias.device_ptr(stream).0,
            topk_ids_gpu.device_ptr(stream).0,
            topk_weights_gpu.device_ptr(stream).0,
            seq_len,
            n_exp,
            top_n,
            cfg.scoring_func,
            cfg.norm_topk_prob && top_n > 1,
            cfg.routed_scaling_factor,
        )?;

        // 2. Routed experts Gate + Up + Clamped SwiGLU.
        let gate_up_grid = ((inter as u32).div_ceil(4), top_n as u32, seq_len as u32);
        match (&moe.experts_w1, &moe.experts_w3) {
            (GpuExpertWeight::Bf16 { data: wg }, GpuExpertWeight::Bf16 { data: wu }) => {
                let func = self
                    .kernels
                    .moe_bf16_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_bf16_gate_up_swiglu")?;
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(wg.device_ptr(stream).0)
                    .arg(wu.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq1,
                    scale: ws1,
                    gs2: gs1,
                },
                GpuExpertWeight::Nvfp4Pe {
                    weight: wq3,
                    scale: ws3,
                    gs2: gs3,
                },
            ) => {
                let func = self
                    .kernels
                    .moe_nvfp4_pe_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_nvfp4_pe_gate_up_swiglu")?;
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(wq1.device_ptr(stream).0)
                    .arg(ws1.device_ptr(stream).0)
                    .arg(gs1.device_ptr(stream).0)
                    .arg(wq3.device_ptr(stream).0)
                    .arg(ws3.device_ptr(stream).0)
                    .arg(gs3.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32)
                    .arg(cfg.swiglu_limit);
                // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::Mxfp4 {
                    weight: wq1,
                    scale: ws1,
                },
                GpuExpertWeight::Mxfp4 {
                    weight: wq3,
                    scale: ws3,
                },
            ) => {
                let func = self
                    .kernels
                    .moe_mxfp4_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_mxfp4_gate_up_swiglu")?;
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(wq1.device_ptr(stream).0)
                    .arg(ws1.device_ptr(stream).0)
                    .arg(wq3.device_ptr(stream).0)
                    .arg(ws3.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32)
                    .arg(cfg.swiglu_limit);
                // SAFETY: exact ABI match for `laminar_moe_mxfp4_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::AbsVq4d256 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4d256 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(
                    *gs1 == *gs3,
                    "AbsVQ-4D-256 w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                let func = self
                    .kernels
                    .moe_absvq4d256_gate_up_swiglu
                    .as_ref()
                    .context("missing laminar_moe_absvq4d256_gate_up_swiglu")?;
                // Note: `laminar_moe_absvq4d256_gate_up_swiglu` applies `fwht256_warp` internally
                // on the raw BF16 `x` rows, so pass `x_in_gpu` directly (no double H_256!).
                let mut a = KernelArgs::default();
                a.arg(x_in_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(c1.device_ptr(stream).0)
                    .arg(s1.device_ptr(stream).0)
                    .arg(c3.device_ptr(stream).0)
                    .arg(s3.device_ptr(stream).0)
                    .arg(self.absvq_4d256_cb.device_ptr(stream).0)
                    .arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32)
                    .arg(*gs1)
                    .arg(cfg.swiglu_limit);
                // SAFETY: exact ABI match for `laminar_moe_absvq4d256_gate_up_swiglu`.
                unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
            }
            (
                GpuExpertWeight::AbsVq4096 {
                    codes: c1,
                    scales: s1,
                    group_shift: gs1,
                },
                GpuExpertWeight::AbsVq4096 {
                    codes: c3,
                    scales: s3,
                    group_shift: gs3,
                },
            ) => {
                ensure!(
                    *gs1 == *gs3,
                    "AbsVQ-8D-4096 w1/w3 group_shift mismatch ({gs1} != {gs3})"
                );
                if let Some(func) = self.kernels.moe_absvq4096_gate_up_swiglu.as_ref() {
                    let mut a = KernelArgs::default();
                    a.arg(x_in_gpu.device_ptr(stream).0)
                        .arg(topk_ids_gpu.device_ptr(stream).0)
                        .arg(c1.device_ptr(stream).0)
                        .arg(s1.device_ptr(stream).0)
                        .arg(c3.device_ptr(stream).0)
                        .arg(s3.device_ptr(stream).0)
                        .arg(self.absvq_4096_cb.device_ptr(stream).0)
                        .arg(expert_hidden_gpu.device_ptr(stream).0)
                        .arg(seq_len as u32)
                        .arg(top_n as u32)
                        .arg(d as u32)
                        .arg(inter as u32)
                        .arg(*gs1)
                        .arg(cfg.swiglu_limit);
                    // SAFETY: exact ABI match for `laminar_moe_absvq4096_gate_up_swiglu`.
                    unsafe { a.launch(stream, func, lcfg(gate_up_grid, (128, 1, 1))) }?;
                } else {
                    // Clean CPU fallback for AbsVQ-8D-4096 w1/w3 until Laminar emits
                    // `laminar_moe_absvq4096_gate_up_swiglu`.
                    let x_bf16 = stream.clone_dtoh(&x_in_gpu.slice(0..seq_len * d))?;
                    let topk_ids = stream.clone_dtoh(&topk_ids_gpu.slice(0..seq_len * top_n))?;
                    let host_ffn = &self.weights.layers[local_li].ffn;
                    let mut expert_hidden_bf16 = vec![0u16; seq_len * top_n * inter];
                    let mut g_buf = vec![0.0f32; inter];
                    let mut u_buf = vec![0.0f32; inter];
                    for t in 0..seq_len {
                        let x_f32 = bf16_bits_slice_to_f32(&x_bf16[t * d..(t + 1) * d]);
                        for k in 0..top_n {
                            let e = topk_ids[t * top_n + k] as usize;
                            host_ffn.experts_w1.expert_matvec(e, &x_f32, &mut g_buf);
                            host_ffn.experts_w3.expert_matvec(e, &x_f32, &mut u_buf);
                            let dst = &mut expert_hidden_bf16
                                [(t * top_n + k) * inter..(t * top_n + k + 1) * inter];
                            for j in 0..inter {
                                let gv = if cfg.swiglu_limit > 0.0 {
                                    g_buf[j].clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
                                } else {
                                    g_buf[j]
                                };
                                let uv = if cfg.swiglu_limit > 0.0 {
                                    u_buf[j].clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
                                } else {
                                    u_buf[j]
                                };
                                let silu = gv / (1.0 + (-gv).exp());
                                dst[j] = bf16::from_f32(silu * uv).to_bits();
                            }
                        }
                    }
                    stream.memcpy_htod(
                        &expert_hidden_bf16,
                        &mut expert_hidden_gpu.slice_mut(0..seq_len * top_n * inter),
                    )?;
                }
            }
            _ => bail!("mismatched or unsupported GPU expert w1/w3 pair format"),
        }

        // 3. Routed experts W2 + weighted combine.
        let down_grid = ((d as u32).div_ceil(4), seq_len as u32, 1);
        match &moe.experts_w2 {
            GpuExpertWeight::Bf16 { data: w2 } => {
                let func = self
                    .kernels
                    .moe_bf16_down_combine
                    .as_ref()
                    .context("missing laminar_moe_bf16_down_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(w2.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_bf16_down_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::Nvfp4Pe {
                weight: w2q,
                scale: w2s,
                gs2: w2g,
            } => {
                let func = self
                    .kernels
                    .moe_nvfp4_pe_w2_combine
                    .as_ref()
                    .context("missing laminar_moe_nvfp4_pe_w2_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(w2q.device_ptr(stream).0)
                    .arg(w2s.device_ptr(stream).0)
                    .arg(w2g.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_nvfp4_pe_w2_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::Mxfp4 {
                weight: w2q,
                scale: w2s,
            } => {
                let func = self
                    .kernels
                    .moe_mxfp4_w2_combine
                    .as_ref()
                    .context("missing laminar_moe_mxfp4_w2_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(w2q.device_ptr(stream).0)
                    .arg(w2s.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32);
                // SAFETY: exact ABI match for `laminar_moe_mxfp4_w2_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::AbsVq4d256 {
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let func = self
                    .kernels
                    .moe_absvq4d256_w2_combine
                    .as_ref()
                    .context("missing laminar_moe_absvq4d256_w2_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(c2.device_ptr(stream).0)
                    .arg(s2.device_ptr(stream).0)
                    .arg(self.absvq_4d256_cb.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32)
                    .arg(*group_shift);
                // SAFETY: exact ABI match for `laminar_moe_absvq4d256_w2_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
            GpuExpertWeight::AbsVq4096 {
                codes: c2,
                scales: s2,
                group_shift,
            } => {
                let func = self
                    .kernels
                    .moe_absvq4096_w2_combine
                    .as_ref()
                    .context("missing laminar_moe_absvq4096_w2_combine")?;
                let mut a = KernelArgs::default();
                a.arg(expert_hidden_gpu.device_ptr(stream).0)
                    .arg(topk_ids_gpu.device_ptr(stream).0)
                    .arg(topk_weights_gpu.device_ptr(stream).0)
                    .arg(c2.device_ptr(stream).0)
                    .arg(s2.device_ptr(stream).0)
                    .arg(self.absvq_4096_cb.device_ptr(stream).0)
                    .arg(out_gpu.device_ptr(stream).0)
                    .arg(seq_len as u32)
                    .arg(top_n as u32)
                    .arg(d as u32)
                    .arg(inter as u32)
                    .arg(*group_shift);
                // SAFETY: exact ABI match for `laminar_moe_absvq4096_w2_combine`.
                unsafe { a.launch(stream, func, lcfg(down_grid, (128, 1, 1))) }?;
            }
        }

        // 4. Shared expert + in-place add into `out_gpu`.
        self.kernels.launch_linear(
            stream,
            &moe.shared_w1,
            x_in_gpu.device_ptr(stream).0,
            sh_gate_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_linear(
            stream,
            &moe.shared_w3,
            x_in_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_clipped_swiglu(
            stream,
            sh_gate_gpu.device_ptr(stream).0,
            sh_up_gpu.device_ptr(stream).0,
            sh_act_gpu.device_ptr(stream).0,
            seq_len * inter,
            cfg.swiglu_limit,
        )?;
        self.kernels.launch_linear(
            stream,
            &moe.shared_w2,
            sh_act_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len,
        )?;
        self.kernels.launch_add_inplace(
            stream,
            out_gpu.device_ptr(stream).0,
            sh_out_gpu.device_ptr(stream).0,
            seq_len * d,
        )
    }
}

// ---------------------------------------------------------------------------
// 5. GPU Speculative Decoding Session (DSpark, DFly-2, DFlash-2, Prompt Lookup)
// ---------------------------------------------------------------------------

/// Unified CUDA GPU speculative decoding session for DeepSeek-V4.1-Flash supporting Plain,
/// Built-in DSpark, DFly-2, DFlash-2, standalone Prompt Lookup, and Hybrid modes with 100%
/// lossless GPU cache rollback.
pub struct Dsv41CudaSpecSession {
    engine: Arc<Dsv41CudaEngine>,
    state: Dsv41CudaState,
    stage0_client: Option<Dsv41Stage0Client>,
    mode: Dsv41SpecMode,
    dspark: Option<(DSparkDrafter, DSparkState)>,
    dfly2: Option<Dfly2Drafter>,
    dflash2: Option<Box<dyn Dsv41Dflash2Bridge>>,
    lookup: PromptLookup,
    sampling: SamplingParams,
    rng: u64,
    adaptive_conf_threshold: Option<f32>,
    anchor_tok: Option<u32>,
    last_dspark_main_hidden: Vec<f32>,
    stats: Dsv41SpecStats,
}

impl Dsv41CudaSpecSession {
    /// Creates a new CUDA speculative session in `mode` with default greedy sampling.
    pub fn new(engine: Arc<Dsv41CudaEngine>, mode: Dsv41SpecMode) -> Result<Self> {
        let state = engine.new_state()?;
        let initial_cap = match mode {
            Dsv41SpecMode::DSparkWithLookup => {
                engine.config().dspark_block_size.clamp(2, MAX_LOOKUP_DRAFT)
            }
            Dsv41SpecMode::DFly2WithLookup => 6,
            _ => 7,
        };
        let lookup_enabled = matches!(
            mode,
            Dsv41SpecMode::PromptLookup
                | Dsv41SpecMode::DSparkWithLookup
                | Dsv41SpecMode::DFly2WithLookup
        );
        let dspark = if matches!(
            mode,
            Dsv41SpecMode::DSpark | Dsv41SpecMode::DSparkWithLookup
        ) {
            let dr = DSparkDrafter::new(Arc::clone(engine.weights()))?;
            let st = dr.new_state();
            Some((dr, st))
        } else {
            None
        };
        Ok(Self {
            engine,
            state,
            stage0_client: None,
            mode,
            dspark,
            dfly2: None,
            dflash2: None,
            lookup: PromptLookup::with_initial_cap(lookup_enabled, initial_cap),
            sampling: SamplingParams::default(),
            rng: 0x1234_5678_9abc_def0,
            adaptive_conf_threshold: None,
            anchor_tok: None,
            last_dspark_main_hidden: Vec::new(),
            stats: Dsv41SpecStats::default(),
        })
    }

    /// Attaches a remote Stage-0 TCP client ([`Dsv41Stage0Client`]) for 2-host pipeline-parallel
    /// CUDA execution (Host A = Stage 0 `[0..cut)` + NVMe Engram, Host B = local Stage 1 `[cut..N)`
    /// + `lm_head` + `DSpark` / `DFly-2` / `DFlash-2` / `PromptLookup`).
    pub fn with_stage0_client(mut self, client: Dsv41Stage0Client) -> Result<Self> {
        let info = client.remote_info();
        let w = self.engine.weights();
        let cfg = &w.config;
        ensure!(
            info.stage_start == 0 && info.stage_end == w.stage_start,
            "remote stage0 range [{}..{}) does not join local stage1 range [{}..{})",
            info.stage_start,
            info.stage_end,
            w.stage_start,
            w.stage_end
        );
        ensure!(
            w.stage_end == cfg.num_hidden_layers,
            "local coordinator stage must end at num_hidden_layers ({}) (got {})",
            cfg.num_hidden_layers,
            w.stage_end
        );
        ensure!(
            info.hc_mult == cfg.hc_mult && info.hidden_size == cfg.hidden_size,
            "remote stage0 geometry (hc_mult={}, hidden_size={}) != local (hc_mult={}, hidden_size={})",
            info.hc_mult,
            info.hidden_size,
            cfg.hc_mult,
            cfg.hidden_size
        );
        self.stage0_client = Some(client);
        Ok(self)
    }

    /// Mutable reference to the attached remote Stage-0 client, if any.
    #[must_use]
    pub const fn stage0_client_mut(&mut self) -> Option<&mut Dsv41Stage0Client> {
        self.stage0_client.as_mut()
    }

    #[must_use]
    pub fn with_dfly2(mut self, drafter: Dfly2Drafter) -> Self {
        let cap = (drafter.config().block_size - 1).clamp(2, MAX_LOOKUP_DRAFT);
        if matches!(self.mode, Dsv41SpecMode::DFly2WithLookup) {
            self.lookup = PromptLookup::with_initial_cap(true, cap);
        }
        self.dfly2 = Some(drafter);
        self
    }

    #[must_use]
    pub fn with_dflash2(mut self, bridge: Box<dyn Dsv41Dflash2Bridge>) -> Self {
        self.dflash2 = Some(bridge);
        self
    }

    #[must_use]
    pub fn with_sampling(mut self, sampling: SamplingParams, seed: u64) -> Self {
        self.sampling = sampling;
        self.rng = seed;
        self
    }

    #[must_use]
    pub const fn stats(&self) -> Dsv41SpecStats {
        self.stats
    }

    #[must_use]
    pub const fn mode(&self) -> Dsv41SpecMode {
        self.mode
    }

    /// Resets GPU caches (including remote Stage 0 if attached), drafter state, lookup index, and
    /// stats for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.state.reset()?;
        if let Some(ref mut client) = self.stage0_client {
            client.reset()?;
        }
        if let Some((_, ref mut st)) = self.dspark {
            st.reset();
        }
        if let Some(ref mut df) = self.dflash2 {
            df.reset();
        }
        self.lookup.reset();
        self.anchor_tok = None;
        self.last_dspark_main_hidden.clear();
        self.stats = Dsv41SpecStats::default();
        Ok(())
    }

    fn forward_target(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        opts: &Dsv41CaptureOpts,
    ) -> Result<Dsv41StageOutput> {
        if let Some(ref mut client) = self.stage0_client {
            let boundary =
                client.forward_tokens(tokens, start_pos, opts.record_rollback_snapshot)?;
            self.engine.forward_stage_cuda(
                &mut self.state,
                Some(tokens),
                Some(&boundary),
                start_pos,
                opts,
            )
        } else {
            self.engine
                .forward_tokens_cuda(&mut self.state, tokens, start_pos, opts)
        }
    }

    fn rollback_target(&mut self, new_len: usize) -> Result<()> {
        let needs_rollback = new_len < self.state.seq_len;
        self.state.rollback_to(new_len)?;
        if needs_rollback && let Some(ref mut client) = self.stage0_client {
            client.rollback_to(new_len)?;
        }
        Ok(())
    }

    fn capture_opts(&self, full_logits: bool, record_rollback: bool) -> Dsv41CaptureOpts {
        let capture_dspark_hidden = self.dspark.is_some();
        let dflash_tap_layers = self
            .dflash2
            .as_ref()
            .map(|b| b.tap_layer_ids().to_vec())
            .unwrap_or_default();
        let capture_dfly2_target_layers = self
            .dfly2
            .as_ref()
            .map(|d| d.config().target_index_layers.clone())
            .unwrap_or_default();
        Dsv41CaptureOpts {
            full_logits,
            capture_dspark_hidden,
            dflash_tap_layers,
            capture_dfly2_target_layers,
            record_rollback_snapshot: record_rollback,
        }
    }

    /// Prefills `prompt` on GPU, seeds active drafters/lookup, and returns the first token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt must be non-empty");
        self.reset()?;
        let opts = self.capture_opts(false, false);
        let out = self.forward_target(prompt, 0, &opts)?;
        let logits = out
            .logits
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("prefill missing logits"))?;
        let first_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);

        if let Some((ref drafter, ref mut st)) = self.dspark {
            let mh = out
                .dspark_main_hidden
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing dspark_main_hidden"))?;
            drafter.seed_prefill(st, mh, prompt.len())?;
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            self.last_dspark_main_hidden = mh[(prompt.len() - 1) * row_dim..].to_vec();
        }
        if let Some(ref mut bridge) = self.dflash2 {
            bridge.observe_accepted_taps(&out.dflash_taps, prompt.len(), 0)?;
        }

        self.lookup.observe_slice(prompt);
        self.lookup.observe_one(first_tok);
        self.anchor_tok = Some(first_tok);
        Ok(first_tok)
    }

    /// Runs one GPU decode/verify round and returns `>= 1` newly emitted tokens.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all 7 speculative modes on CUDA GPU with unified verification and rollback"
    )]
    pub fn step_round(&mut self, max_remaining: usize) -> Result<Vec<u32>> {
        let anchor_tok = self
            .anchor_tok
            .ok_or_else(|| anyhow::anyhow!("step_round called before prefill"))?;
        if max_remaining == 0 {
            return Ok(Vec::new());
        }
        let start_pos = self.state.seq_len;
        let vocab = self.engine.config().vocab_size;

        if self.mode == Dsv41SpecMode::None || max_remaining == 1 {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            if let Some((ref drafter, ref mut st)) = self.dspark
                && let Some(ref mh) = out.dspark_main_hidden
            {
                drafter.commit_accepted(st, mh, 1, start_pos)?;
                self.last_dspark_main_hidden.clone_from(mh);
            }
            if let Some(ref mut bridge) = self.dflash2 {
                bridge.observe_accepted_taps(&out.dflash_taps, 1, start_pos)?;
            }
            self.lookup.observe_one(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let max_draft = (max_remaining - 1).min(MAX_LOOKUP_DRAFT);
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_logits: Option<Vec<Vec<f32>>> = None;
        let mut dflash_step: Option<Dflash2DraftStep> = None;
        let mut used_lookup = false;

        match self.mode {
            Dsv41SpecMode::None => unreachable!(),
            Dsv41SpecMode::PromptLookup => {
                let mut buf = Vec::new();
                if self.lookup.propose_with_hint(None, max_draft, &mut buf) {
                    draft_tokens = buf;
                    used_lookup = true;
                }
            }
            Dsv41SpecMode::DSpark | Dsv41SpecMode::DSparkWithLookup => {
                let (drafter, st) = self
                    .dspark
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DSpark drafter not initialized"))?;
                let d_out = drafter.draft_block(
                    st,
                    anchor_tok,
                    &self.last_dspark_main_hidden,
                    start_pos - 1,
                    self.sampling.temperature,
                    self.adaptive_conf_threshold,
                    &mut self.rng,
                )?;
                let t1_hint = d_out.tokens.first().copied();
                let mut lookup_buf = Vec::new();
                if self.mode == Dsv41SpecMode::DSparkWithLookup
                    && self
                        .lookup
                        .propose_with_hint(t1_hint, max_draft, &mut lookup_buf)
                {
                    draft_tokens = lookup_buf;
                    used_lookup = true;
                } else {
                    let take = d_out.tokens.len().min(max_draft);
                    draft_tokens = d_out.tokens[..take].to_vec();
                    draft_logits = Some(d_out.logits[..take].to_vec());
                }
            }
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup => {
                let drafter = self
                    .dfly2
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DFly-2 drafter not attached"))?;
                let target_st = self.engine.build_dfly2_target_state(
                    &self.state,
                    &drafter.config().target_kv_layers,
                    &drafter.config().target_index_layers,
                )?;
                let d_out = drafter.draft_block(
                    anchor_tok,
                    &target_st.last_final_norm_hidden,
                    &target_st.layer_contexts,
                    start_pos,
                    self.sampling.temperature,
                    &mut self.rng,
                )?;
                let t1_hint = d_out.tokens.first().copied();
                let mut lookup_buf = Vec::new();
                if self.mode == Dsv41SpecMode::DFly2WithLookup
                    && self
                        .lookup
                        .propose_with_hint(t1_hint, max_draft, &mut lookup_buf)
                {
                    draft_tokens = lookup_buf;
                    used_lookup = true;
                } else {
                    let take = d_out.tokens.len().min(max_draft);
                    draft_tokens = d_out.tokens[..take].to_vec();
                    draft_logits = Some(d_out.logits[..take].to_vec());
                }
            }
            Dsv41SpecMode::DFlash2 => {
                let bridge = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("DFlash-2 bridge not attached"))?;
                let mut step =
                    bridge.propose_draft(anchor_tok, start_pos, &self.sampling, &mut self.rng)?;
                if step.draft_tokens.len() > max_draft {
                    step.draft_tokens.truncate(max_draft);
                    step.proposal_q_rows.truncate(max_draft);
                }
                draft_tokens.clone_from(&step.draft_tokens);
                dflash_step = Some(step);
            }
        }

        if draft_tokens.is_empty() {
            let opts = self.capture_opts(false, false);
            let out = self.forward_target(&[anchor_tok], start_pos, &opts)?;
            let logits = out.logits.as_ref().expect("logits");
            let next_tok = sample_logits_host(logits, &self.sampling, &mut self.rng);
            self.lookup.record_outcome(0, 0);
            self.lookup.observe_one(next_tok);
            self.anchor_tok = Some(next_tok);
            self.stats.rounds += 1;
            self.stats.total_tokens += 1;
            return Ok(vec![next_tok]);
        }

        let mut verify_ids = Vec::with_capacity(draft_tokens.len() + 1);
        verify_ids.push(anchor_tok);
        verify_ids.extend_from_slice(&draft_tokens);
        let opts = self.capture_opts(true, true);
        let out = self.forward_target(&verify_ids, start_pos, &opts)?;
        let verify_logits = out.logits.as_ref().expect("full verify logits");

        let outcome: Dflash2VerifyOutcome = if let Some(ref step) = dflash_step {
            let bridge = self.dflash2.as_ref().expect("dflash2 bridge");
            if self.sampling.temperature <= 0.0 {
                let mut target_argmax = Vec::with_capacity(step.draft_tokens.len() + 1);
                for i in 0..=step.draft_tokens.len() {
                    target_argmax.push(argmax_f32(&verify_logits[i * vocab..(i + 1) * vocab]));
                }
                verify_dflash2_greedy(&step.draft_tokens, &target_argmax)
            } else if let Some(cand_ids) = bridge.last_cand_ids() {
                verify_dflash2_stochastic(
                    verify_logits,
                    cand_ids,
                    &step.draft_tokens,
                    &step.proposal_q_rows,
                    vocab,
                    bridge.spec().selector_top_k,
                    &self.sampling,
                    &mut self.rng,
                )
            } else {
                verify_full_vocab_coupled(
                    verify_logits,
                    vocab,
                    &step.draft_tokens,
                    None,
                    &self.sampling,
                    &mut self.rng,
                )
            }
        } else {
            verify_full_vocab_coupled(
                verify_logits,
                vocab,
                &draft_tokens,
                draft_logits.as_deref(),
                &self.sampling,
                &mut self.rng,
            )
        };

        let committed = outcome.committed_tokens;
        self.rollback_target(start_pos + committed)?;

        if let Some((ref drafter, ref mut st)) = self.dspark
            && let Some(ref mh) = out.dspark_main_hidden
        {
            let row_dim = self.engine.config().dspark_target_layer_ids.len()
                * self.engine.config().hidden_size;
            drafter.commit_accepted(st, &mh[..committed * row_dim], committed, start_pos)?;
            self.last_dspark_main_hidden =
                mh[(committed - 1) * row_dim..committed * row_dim].to_vec();
        }
        if let Some(ref mut bridge) = self.dflash2 {
            let d = self.engine.config().hidden_size;
            let trimmed: Vec<Vec<f32>> = out
                .dflash_taps
                .iter()
                .map(|t| t[..committed * d].to_vec())
                .collect();
            bridge.observe_accepted_taps(&trimmed, committed, start_pos)?;
            self.stats.dflash2_stats.record(&outcome);
        }

        if used_lookup {
            self.lookup
                .record_outcome(outcome.proposed_drafts, outcome.accepted_drafts);
            self.stats.lookup_rounds += 1;
            self.stats.lookup_drafted += outcome.proposed_drafts;
            self.stats.lookup_accepted += outcome.accepted_drafts;
        } else {
            self.lookup.record_outcome(0, 0);
        }
        self.lookup.observe_slice(&outcome.emitted);

        self.anchor_tok = outcome.emitted.last().copied();
        self.stats.rounds += 1;
        self.stats.drafted += outcome.proposed_drafts;
        self.stats.accepted += outcome.accepted_drafts;
        self.stats.total_tokens += outcome.emitted.len();

        Ok(outcome.emitted)
    }

    /// Generates `max_new_tokens` tokens on GPU following `prompt`.
    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let first = self.prefill(prompt)?;
        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(first);
        while out.len() < max_new_tokens {
            let rem = max_new_tokens - out.len();
            let chunk = self.step_round(rem)?;
            out.extend_from_slice(&chunk);
        }
        out.truncate(max_new_tokens);
        Ok(out)
    }
}
