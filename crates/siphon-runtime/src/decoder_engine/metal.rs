//! Apple Silicon Metal [`DeviceDriver`] adapter for [`super::unified::LaminarDecoderBackend`].
//!
//! All layer orchestration, KV cache management, LoRA FuseSpec deltas, and `DFlash-2` speculative
//! drafting live in [`super::unified`], [`super::unified_layers`], and [`super::dflash_unified`].
//! This file implements only the thin Metal hardware driver (`MetalDriver`):
//! - Canonical MSL / Metal 4 pipeline compilation (`GenericMetalPipelines`),
//! - Lazy single-command-buffer batching (`MetalCmdEncoder`),
//! - Zero-copy unified-memory buffer transfers (`MetalBuffer`),
//! - Metal 4 / MSL 3.1 NVFP4 + BF16 GEMM/GEMV/fused-add fast paths,
//! - Optional `Mistral5MetalOps` hook.

use std::{collections::BTreeSet, path::Path, time::Instant};

use anyhow::{Context as _, Result, bail};
use siphon::{DecoderArchSpec, MAX_ATTN_PART_SLOTS};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision, emit_canonical_decoder_metal_source,
};

use super::{
    DEFAULT_DECODER_PREFILL_CHUNK, DecoderLoadOptions, GenericDecoderEngine,
    driver::{
        BufSlice, DeviceDriver, DriverCaps, DsaSliceArgs, GdpSliceArgs, GraphMode, KernelArgs,
        KernelId, LinearCtx, MAX_KERNEL_BUFS, MAX_KERNEL_SCALARS, WideResidualArgs,
    },
    metal_dense_moe::DenseMoeMetalPipelines,
    mistral5_metal::Mistral5MetalOps,
    unified::{LaminarDecoderBackend, load_stage_checkpoint},
};
use crate::{
    linear_weights::{LinearWeight, Nvfp4Linear},
    metal::{
        MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline,
        canonical::{
            GemmBf16Params, GemmQkvgParams, Nvfp4LinearPipelines, dispatch_bf16_gemm,
            dispatch_nvfp4_gate_up_swiglu, dispatch_nvfp4_linear_ex, dispatch_nvfp4_lm_head,
            dispatch_nvfp4_qkvg, metal_dispatch,
        },
        device::MetalShardAllocator,
    },
    weight_loader::DeviceAllocator as _,
};

const fn choose_attn_splits_metal(eff_kv_len: usize, n_toks: usize) -> u32 {
    if n_toks >= 32 || eff_kv_len <= 256 {
        return 1;
    }
    let max_sp = (MAX_ATTN_PART_SLOTS / n_toks) as u32;
    let raw = if n_toks == 1 {
        if eff_kv_len <= 1024 {
            16
        } else if eff_kv_len <= 2048 {
            32
        } else if eff_kv_len <= 131_072 {
            64
        } else {
            128
        }
    } else if n_toks <= 4 {
        if eff_kv_len <= 2048 { 8 } else { 16 }
    } else if eff_kv_len <= 2048 {
        4
    } else {
        8
    };
    if raw > max_sp {
        if max_sp > 0 { max_sp } else { 1 }
    } else {
        raw
    }
}

/// Maximum concurrent request slots supported by [`MetalDecoderBackend`].
pub const MAX_GENERIC_METAL_BATCH: usize = 16;

/// Default prefill chunk size on Apple10+ Metal 4 Neural Accelerators for [`MetalDecoderBackend`].
pub const DEFAULT_DECODER_METAL4_PREFILL_CHUNK: usize = 512;

/// Canonical `laminar_*` Metal compute pipelines required by an attached `DFlash-2` drafter.
struct DflashMetalPipelines {
    gemm_bf16: MetalPipeline,
    gemm_bf16_small_n: MetalPipeline,
    dflash_qk_norm_rope_kv: MetalPipeline,
    dflash_conv_apply: MetalPipeline,
    dflash_attn_bf16: MetalPipeline,
    dflash_topk_vocab: MetalPipeline,
    dflash_selector_score: MetalPipeline,
    dflash_pack_taps: MetalPipeline,
}

impl DflashMetalPipelines {
    fn compile(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        let specs: [(&str, u32, u32); 8] = [
            ("laminar_gemm_bf16", 128, (1 << 0) | (1 << 1) | (1 << 3)),
            (
                "laminar_gemm_bf16_small_n",
                256,
                (1 << 0) | (1 << 1) | (1 << 3),
            ),
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                0,
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7),
            ),
            (
                "laminar_dflash_conv_apply",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
            ),
            (
                "laminar_dflash_attn_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
            ),
            ("laminar_dflash_topk_vocab", 0, (1 << 0) | (1 << 3)),
            ("laminar_dflash_selector_score", 0, 0x1F | (1 << 6)),
            ("laminar_dflash_pack_taps", 0, 0x1F | (1 << 6)),
        ];
        let mut iter = compile_metal_pso_batch(dev, lib, &specs)?.into_iter();
        let mut next = || iter.next().expect("compiled DFlash pipeline");
        Ok(Self {
            gemm_bf16: next(),
            gemm_bf16_small_n: next(),
            dflash_qk_norm_rope_kv: next(),
            dflash_conv_apply: next(),
            dflash_attn_bf16: next(),
            dflash_topk_vocab: next(),
            dflash_selector_score: next(),
            dflash_pack_taps: next(),
        })
    }
}

pub(super) fn compile_metal_pso_batch(
    dev: &MetalDevice,
    lib: &MetalLibrary,
    specs: &[(&str, u32, u32)],
) -> Result<Vec<MetalPipeline>> {
    if lib.archive_loaded() || specs.len() <= 2 {
        return specs
            .iter()
            .map(|&(name, max_tg, imm)| {
                dev.create_pipeline_with_opts(lib, name, true, max_tg, imm, &[])
            })
            .collect();
    }
    let n_workers = std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, 8)
        .min(specs.len());
    let chunk = specs.len().div_ceil(n_workers);
    std::thread::scope(|s| {
        let handles: Vec<_> = specs
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || -> Result<Vec<MetalPipeline>> {
                    part.iter()
                        .map(|&(name, max_tg, imm)| {
                            dev.create_pipeline_with_opts(lib, name, true, max_tg, imm, &[])
                        })
                        .collect()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(specs.len());
        for h in handles {
            out.extend(
                h.join()
                    .map_err(|_| anyhow::anyhow!("Metal PSO worker thread panicked"))??,
            );
        }
        Ok(out)
    })
}

struct GenericMetalPipelines {
    lib: MetalLibrary,
    is_metal4: bool,
    archive_hit: bool,
    compile_secs: f64,
    rmsnorm_bf16: MetalPipeline,
    post_norm_add_rmsnorm: MetalPipeline,
    embed_nvfp4: Option<MetalPipeline>,
    nvfp4: Option<Nvfp4LinearPipelines>,
    gemm_bf16: Option<MetalPipeline>,
    qk_norm_rope_kv_bf16: Option<MetalPipeline>,
    qk_norm_kv_nvfp4: Option<MetalPipeline>,
    dflash_qk_norm_rope_kv: Option<MetalPipeline>,
    gqa_attn_bf16: Option<MetalPipeline>,
    gqa_attn_bf16_splitk: Option<MetalPipeline>,
    gqa_attn_nvfp4_splitk: Option<MetalPipeline>,
    gqa_attn_splitk_reduce: Option<MetalPipeline>,
    qk_norm_rope_kv_bf16_batched: Option<MetalPipeline>,
    qk_norm_kv_nvfp4_batched: Option<MetalPipeline>,
    gqa_attn_bf16_batched: Option<MetalPipeline>,
    gqa_attn_bf16_batched_splitk: Option<MetalPipeline>,
    gqa_attn_nvfp4_splitk_batched: Option<MetalPipeline>,
    swiglu_bf16: MetalPipeline,
    relu2_bf16: MetalPipeline,
    add_inplace_bf16: MetalPipeline,
    argmax_f32: MetalPipeline,
    router_gemm_bf16_f32: Option<MetalPipeline>,
    moe_router_sigmoid_bias: Option<MetalPipeline>,
    moe_router_group_topk: Option<MetalPipeline>,
    moe_bf16_w1_relu2: Option<MetalPipeline>,
    moe_nvfp4_w1_relu2: Option<MetalPipeline>,
    moe_bf16_down_combine: Option<MetalPipeline>,
    moe_nvfp4_w2_combine: Option<MetalPipeline>,
    mamba2_conv1d_silu: Option<MetalPipeline>,
    mamba2_ssd_scan: Option<MetalPipeline>,
    mamba_rmsnorm_gated: Option<MetalPipeline>,
    ihc_pre_mix_bf16: Option<MetalPipeline>,
    ihc_post_inject_bf16: Option<MetalPipeline>,
    compressed_indexer_key_pool_f32: Option<MetalPipeline>,
    compressed_indexer_group_score_f32: Option<MetalPipeline>,
    attn_sigmoid_gate_bf16: Option<MetalPipeline>,
    gemm_fp8_b128_bf16: Option<MetalPipeline>,
    gemm_int4_g128_bf16: Option<MetalPipeline>,
    bmm_strided_bf16: Option<MetalPipeline>,
    moe_int4_g128_gate_up_swiglu_bf16: Option<MetalPipeline>,
    moe_int4_g128_down_combine_bf16: Option<MetalPipeline>,
    dfly_mtp_fusion_bf16: Option<MetalPipeline>,
    dfly_mtp_slot_add_bf16: Option<MetalPipeline>,
    dfly_build_draft_idx_i32: Option<MetalPipeline>,
    dfly_lc_add_argmax_conf_bf16: Option<MetalPipeline>,
    dfly_lc_embed_norm_concat_bf16: Option<MetalPipeline>,
    dfly_slot_scale_residual_bf16: Option<MetalPipeline>,
    mla_sparse_kv_share_attn_sink_bf16: Option<MetalPipeline>,
    mla_kv_rope_prep_bf16: Option<MetalPipeline>,
    mla_swa_topk_i32: Option<MetalPipeline>,
    indexer_tok_k_append_f32: Option<MetalPipeline>,
    compressed_indexer_key_pool_rope_f32: Option<MetalPipeline>,
    compressed_indexer_q_rope_f32: Option<MetalPipeline>,
    compressed_indexer_select_topk_i32: Option<MetalPipeline>,
    compressed_indexer_expand_groups_i32: Option<MetalPipeline>,
    engram_gated_residual_bf16: Option<MetalPipeline>,
    ihc_post_inject_pre_mix_bf16: Option<MetalPipeline>,
    moe_csr_group_u32: Option<MetalPipeline>,
    moe_int4_g128_gate_up_swiglu_csr_bf16: Option<MetalPipeline>,
    moe_int4_g128_down_csr_bf16: Option<MetalPipeline>,
    moe_weighted_combine_bf16: Option<MetalPipeline>,
    dense_moe: Option<DenseMoeMetalPipelines>,
    dflash: Option<DflashMetalPipelines>,
}

impl GenericMetalPipelines {
    #[expect(
        clippy::too_many_lines,
        reason = "compiles all selected canonical Metal pipelines with PSO hints in parallel"
    )]
    fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let t_compile = Instant::now();
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical decoder MSL source from laminar-core")?;
        let lib = dev.compile_source(&src)?;
        let is_metal4 = lib.is_metal4();
        let archive_hit = lib.archive_loaded();
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);

        let all_specs: [(&str, u32, u32, bool); 60] = [
            (
                "laminar_rmsnorm_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                true,
            ),
            (
                "laminar_post_norm_add_rmsnorm_bf16",
                0,
                (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5),
                true,
            ),
            (
                "laminar_swiglu_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                true,
            ),
            ("laminar_relu2_bf16", 0, (1 << 0) | (1 << 2), true),
            ("laminar_add_inplace_bf16", 0, (1 << 1) | (1 << 2), true),
            ("laminar_argmax_f32", 0, (1 << 0) | (1 << 2), true),
            (
                "laminar_embed_nvfp4_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
                false,
            ),
            (
                "laminar_gemm_bf16",
                128,
                (1 << 0) | (1 << 1) | (1 << 3),
                false,
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16",
                0,
                (1 << 2) | (1 << 5),
                false,
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4",
                0,
                (1 << 2) | (1 << 7),
                false,
            ),
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                0,
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_bf16",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_splitk",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 5),
                false,
            ),
            ("laminar_gqa_attn_nvfp4_splitk", 0, 0x1F | (1 << 7), false),
            (
                "laminar_gqa_attn_splitk_reduce",
                0,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4),
                false,
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16_batched",
                0,
                (1 << 2) | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4_batched",
                0,
                (1 << 2) | (1 << 7) | (1 << 8) | (1 << 9),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_batched",
                0,
                0x0F | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_bf16_batched_splitk",
                0,
                0x07 | (1 << 5) | (1 << 6) | (1 << 7),
                false,
            ),
            (
                "laminar_gqa_attn_nvfp4_splitk_batched",
                0,
                0x1F | (1 << 7) | (1 << 8) | (1 << 9),
                false,
            ),
            (
                "laminar_moe_router_gemm_bf16_f32",
                0,
                (1 << 0) | (1 << 1) | (1 << 3),
                false,
            ),
            (
                "laminar_moe_router_sigmoid_bias_topk",
                0,
                (1 << 0) | (1 << 1) | (1 << 4),
                false,
            ),
            ("laminar_moe_bf16_w1_relu2", 0, 0, false),
            ("laminar_moe_nvfp4_w1_relu2", 0, 0, false),
            ("laminar_moe_bf16_down_combine", 0, 0, false),
            ("laminar_moe_nvfp4_w2_combine", 0, 0, false),
            ("laminar_mamba2_conv1d_silu", 0, 0, false),
            ("laminar_mamba2_ssd_scan", 0, 0, false),
            ("laminar_mamba_rmsnorm_gated_bf16", 0, 0, false),
            (
                "laminar_moe_router_group_topk",
                0,
                (1 << 0) | (1 << 1) | (1 << 4),
                false,
            ),
            ("laminar_ihc_pre_mix_bf16", 0, 0, false),
            ("laminar_ihc_post_inject_bf16", 0, 0, false),
            ("laminar_compressed_indexer_key_pool_f32", 0, 0, false),
            ("laminar_compressed_indexer_group_score_f32", 0, 0, false),
            ("laminar_attn_sigmoid_gate_bf16", 0, 0, false),
            ("laminar_gemm_fp8_b128_bf16", 0, 0, false),
            ("laminar_gemm_int4_g128_bf16", 0, 0, false),
            ("laminar_bmm_strided_bf16", 0, 0, false),
            ("laminar_moe_int4_g128_gate_up_swiglu_bf16", 0, 0, false),
            ("laminar_moe_int4_g128_down_combine_bf16", 0, 0, false),
            ("laminar_dfly_mtp_fusion_bf16", 0, 0, false),
            ("laminar_dfly_mtp_slot_add_bf16", 0, 0, false),
            ("laminar_dfly_build_draft_idx_i32", 0, 0, false),
            ("laminar_dfly_lc_add_argmax_conf_bf16", 0, 0, false),
            ("laminar_dfly_lc_embed_norm_concat_bf16", 0, 0, false),
            ("laminar_dfly_slot_scale_residual_bf16", 0, 0, false),
            ("laminar_mla_sparse_kv_share_attn_sink_bf16", 0, 0, false),
            ("laminar_mla_kv_rope_prep_bf16", 0, 0, false),
            ("laminar_mla_swa_topk_i32", 0, 0, false),
            ("laminar_indexer_tok_k_append_f32", 0, 0, false),
            ("laminar_compressed_indexer_key_pool_rope_f32", 0, 0, false),
            ("laminar_compressed_indexer_q_rope_f32", 0, 0, false),
            ("laminar_compressed_indexer_select_topk_i32", 0, 0, false),
            ("laminar_compressed_indexer_expand_groups_i32", 0, 0, false),
            ("laminar_engram_gated_residual_bf16", 0, 0, false),
            ("laminar_ihc_post_inject_pre_mix_bf16", 0, 0, false),
            ("laminar_moe_csr_group_u32", 0, 0, false),
            ("laminar_moe_int4_g128_gate_up_swiglu_csr_bf16", 0, 0, false),
            ("laminar_moe_int4_g128_down_csr_bf16", 0, 0, false),
            ("laminar_moe_weighted_combine_bf16", 0, 0, false),
        ];
        let active_indices: Vec<usize> = all_specs
            .iter()
            .enumerate()
            .filter_map(|(idx, &(name, _, _, req))| (req || selected.contains(name)).then_some(idx))
            .collect();
        let active_specs: Vec<(&str, u32, u32)> = active_indices
            .iter()
            .map(|&idx| (all_specs[idx].0, all_specs[idx].1, all_specs[idx].2))
            .collect();

        let has_dense_moe = bundle_spec.metal4_fast_path_flags().dense_moe_fast;
        let (compiled_base, nvfp4, dflash, dense_moe) = std::thread::scope(|s| -> Result<_> {
            let h_nvfp4 = has_nvfp4.then(|| s.spawn(|| Nvfp4LinearPipelines::compile(dev, &lib)));
            let h_dflash = bundle_spec
                .include_dflash
                .then(|| s.spawn(|| DflashMetalPipelines::compile(dev, &lib)));
            let h_dense_moe = has_dense_moe
                .then(|| s.spawn(|| DenseMoeMetalPipelines::compile(dev, &lib, is_metal4)));
            let base_pipes = compile_metal_pso_batch(dev, &lib, &active_specs)?;
            let nvfp4 = h_nvfp4
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("NVFP4 Metal PSO thread panicked"))?
                })
                .transpose()?;
            let dflash = h_dflash
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("DFlash Metal PSO thread panicked"))?
                })
                .transpose()?;
            let dense_moe = h_dense_moe
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("DenseMoE Metal PSO thread panicked"))?
                })
                .transpose()?;
            Ok((base_pipes, nvfp4, dflash, dense_moe))
        })?;

        let mut slots: Vec<Option<MetalPipeline>> = (0..all_specs.len()).map(|_| None).collect();
        for (idx, pipe) in active_indices.into_iter().zip(compiled_base) {
            slots[idx] = Some(pipe);
        }
        let mut iter = slots.into_iter();
        let mut next = || iter.next().flatten();
        let compile_secs = t_compile.elapsed().as_secs_f64();
        let pipes = Self {
            is_metal4,
            archive_hit,
            compile_secs,
            rmsnorm_bf16: next().expect("rmsnorm_bf16"),
            post_norm_add_rmsnorm: next().expect("post_norm_add_rmsnorm"),
            swiglu_bf16: next().expect("swiglu_bf16"),
            relu2_bf16: next().expect("relu2_bf16"),
            add_inplace_bf16: next().expect("add_inplace_bf16"),
            argmax_f32: next().expect("argmax_f32"),
            embed_nvfp4: next(),
            gemm_bf16: next(),
            qk_norm_rope_kv_bf16: next(),
            qk_norm_kv_nvfp4: next(),
            dflash_qk_norm_rope_kv: next(),
            gqa_attn_bf16: next(),
            gqa_attn_bf16_splitk: next(),
            gqa_attn_nvfp4_splitk: next(),
            gqa_attn_splitk_reduce: next(),
            qk_norm_rope_kv_bf16_batched: next(),
            qk_norm_kv_nvfp4_batched: next(),
            gqa_attn_bf16_batched: next(),
            gqa_attn_bf16_batched_splitk: next(),
            gqa_attn_nvfp4_splitk_batched: next(),
            router_gemm_bf16_f32: next(),
            moe_router_sigmoid_bias: next(),
            moe_bf16_w1_relu2: next(),
            moe_nvfp4_w1_relu2: next(),
            moe_bf16_down_combine: next(),
            moe_nvfp4_w2_combine: next(),
            mamba2_conv1d_silu: next(),
            mamba2_ssd_scan: next(),
            mamba_rmsnorm_gated: next(),
            moe_router_group_topk: next(),
            ihc_pre_mix_bf16: next(),
            ihc_post_inject_bf16: next(),
            compressed_indexer_key_pool_f32: next(),
            compressed_indexer_group_score_f32: next(),
            attn_sigmoid_gate_bf16: next(),
            gemm_fp8_b128_bf16: next(),
            gemm_int4_g128_bf16: next(),
            bmm_strided_bf16: next(),
            moe_int4_g128_gate_up_swiglu_bf16: next(),
            moe_int4_g128_down_combine_bf16: next(),
            dfly_mtp_fusion_bf16: next(),
            dfly_mtp_slot_add_bf16: next(),
            dfly_build_draft_idx_i32: next(),
            dfly_lc_add_argmax_conf_bf16: next(),
            dfly_lc_embed_norm_concat_bf16: next(),
            dfly_slot_scale_residual_bf16: next(),
            mla_sparse_kv_share_attn_sink_bf16: next(),
            mla_kv_rope_prep_bf16: next(),
            mla_swa_topk_i32: next(),
            indexer_tok_k_append_f32: next(),
            compressed_indexer_key_pool_rope_f32: next(),
            compressed_indexer_q_rope_f32: next(),
            compressed_indexer_select_topk_i32: next(),
            compressed_indexer_expand_groups_i32: next(),
            engram_gated_residual_bf16: next(),
            ihc_post_inject_pre_mix_bf16: next(),
            moe_csr_group_u32: next(),
            moe_int4_g128_gate_up_swiglu_csr_bf16: next(),
            moe_int4_g128_down_csr_bf16: next(),
            moe_weighted_combine_bf16: next(),
            dense_moe,
            nvfp4,
            dflash,
            lib,
        };
        pipes.lib.flush_archive();
        Ok(pipes)
    }

    fn resolve(&self, id: KernelId) -> Option<&MetalPipeline> {
        match id {
            KernelId::RmsNormBf16 => Some(&self.rmsnorm_bf16),
            KernelId::PostNormAddRmsNormBf16 => Some(&self.post_norm_add_rmsnorm),
            KernelId::AddInplaceBf16 => Some(&self.add_inplace_bf16),
            KernelId::SwigluBf16 => Some(&self.swiglu_bf16),
            KernelId::Relu2Bf16 => Some(&self.relu2_bf16),
            KernelId::ArgmaxF32 => Some(&self.argmax_f32),
            KernelId::EmbedNvfp4Bf16 => self.embed_nvfp4.as_ref(),
            KernelId::QkNormRopeKvBf16 => self.qk_norm_rope_kv_bf16.as_ref(),
            KernelId::QkNormKvNvfp4 => self.qk_norm_kv_nvfp4.as_ref(),
            KernelId::DflashQkNormRopeKv => self
                .dflash_qk_norm_rope_kv
                .as_ref()
                .or_else(|| self.dflash.as_ref().map(|d| &d.dflash_qk_norm_rope_kv)),
            KernelId::GqaAttnBf16 => self.gqa_attn_bf16.as_ref(),
            KernelId::GqaAttnBf16Splitk => self.gqa_attn_bf16_splitk.as_ref(),
            KernelId::GqaAttnNvfp4Splitk => self.gqa_attn_nvfp4_splitk.as_ref(),
            KernelId::GqaAttnSplitkReduce => self.gqa_attn_splitk_reduce.as_ref(),
            KernelId::QkNormRopeKvBf16Batched => self.qk_norm_rope_kv_bf16_batched.as_ref(),
            KernelId::QkNormKvNvfp4Batched => self.qk_norm_kv_nvfp4_batched.as_ref(),
            KernelId::GqaAttnBf16Batched => self.gqa_attn_bf16_batched.as_ref(),
            KernelId::GqaAttnBf16BatchedSplitk => self.gqa_attn_bf16_batched_splitk.as_ref(),
            KernelId::GqaAttnNvfp4SplitkBatched => self.gqa_attn_nvfp4_splitk_batched.as_ref(),
            KernelId::MoeRouterGemmBf16F32 => self.router_gemm_bf16_f32.as_ref(),
            KernelId::MoeRouterSigmoidBiasTopk => self.moe_router_sigmoid_bias.as_ref(),
            KernelId::MoeRouterGroupTopk => self.moe_router_group_topk.as_ref(),
            KernelId::MoeBf16W1Relu2 => self.moe_bf16_w1_relu2.as_ref(),
            KernelId::MoeNvfp4W1Relu2 => self.moe_nvfp4_w1_relu2.as_ref(),
            KernelId::MoeBf16DownCombine => self.moe_bf16_down_combine.as_ref(),
            KernelId::MoeNvfp4W2Combine => self.moe_nvfp4_w2_combine.as_ref(),
            KernelId::Mamba2Conv1dSilu => self.mamba2_conv1d_silu.as_ref(),
            KernelId::Mamba2SsdScan => self.mamba2_ssd_scan.as_ref(),
            KernelId::MambaRmsnormGatedBf16 => self.mamba_rmsnorm_gated.as_ref(),
            KernelId::DflashConvApply => self.dflash.as_ref().map(|d| &d.dflash_conv_apply),
            KernelId::DflashAttnBf16 => self.dflash.as_ref().map(|d| &d.dflash_attn_bf16),
            KernelId::DflashTopkVocab => self.dflash.as_ref().map(|d| &d.dflash_topk_vocab),
            KernelId::DflashPackTaps => self.dflash.as_ref().map(|d| &d.dflash_pack_taps),
            KernelId::DflashSelectorScore => self.dflash.as_ref().map(|d| &d.dflash_selector_score),
            KernelId::IhcPreMixBf16 => self.ihc_pre_mix_bf16.as_ref(),
            KernelId::IhcPostInjectBf16 => self.ihc_post_inject_bf16.as_ref(),
            KernelId::CompressedIndexerKeyPoolF32 => self.compressed_indexer_key_pool_f32.as_ref(),
            KernelId::CompressedIndexerGroupScoreF32 => {
                self.compressed_indexer_group_score_f32.as_ref()
            }
            KernelId::AttnSigmoidGateBf16 => self.attn_sigmoid_gate_bf16.as_ref(),
            KernelId::GemmFp8B128Bf16 => self.gemm_fp8_b128_bf16.as_ref(),
            KernelId::GemmInt4G128Bf16 => self.gemm_int4_g128_bf16.as_ref(),
            KernelId::BmmStridedBf16 => self.bmm_strided_bf16.as_ref(),
            KernelId::MoeInt4G128GateUpSwigluBf16 => {
                self.moe_int4_g128_gate_up_swiglu_bf16.as_ref()
            }
            KernelId::MoeInt4G128DownCombineBf16 => self.moe_int4_g128_down_combine_bf16.as_ref(),
            KernelId::DflyMtpFusionBf16 => self.dfly_mtp_fusion_bf16.as_ref(),
            KernelId::DflyMtpSlotAddBf16 => self.dfly_mtp_slot_add_bf16.as_ref(),
            KernelId::DflyBuildDraftIdxI32 => self.dfly_build_draft_idx_i32.as_ref(),
            KernelId::DflyLcAddArgmaxConfBf16 => self.dfly_lc_add_argmax_conf_bf16.as_ref(),
            KernelId::DflyLcEmbedNormConcatBf16 => self.dfly_lc_embed_norm_concat_bf16.as_ref(),
            KernelId::DflySlotScaleResidualBf16 => self.dfly_slot_scale_residual_bf16.as_ref(),
            KernelId::MlaSparseKvShareAttnSinkBf16 => {
                self.mla_sparse_kv_share_attn_sink_bf16.as_ref()
            }
            KernelId::MlaKvRopePrepBf16 => self.mla_kv_rope_prep_bf16.as_ref(),
            KernelId::MlaSwaTopkI32 => self.mla_swa_topk_i32.as_ref(),
            KernelId::IndexerTokKAppendF32 => self.indexer_tok_k_append_f32.as_ref(),
            KernelId::CompressedIndexerKeyPoolRopeF32 => {
                self.compressed_indexer_key_pool_rope_f32.as_ref()
            }
            KernelId::CompressedIndexerQRopeF32 => self.compressed_indexer_q_rope_f32.as_ref(),
            KernelId::CompressedIndexerSelectTopkI32 => {
                self.compressed_indexer_select_topk_i32.as_ref()
            }
            KernelId::CompressedIndexerExpandGroupsI32 => {
                self.compressed_indexer_expand_groups_i32.as_ref()
            }
            KernelId::EngramGatedResidualBf16 => self.engram_gated_residual_bf16.as_ref(),
            KernelId::IhcPostInjectPreMixBf16 => self.ihc_post_inject_pre_mix_bf16.as_ref(),
            KernelId::MoeCsrGroupU32 => self.moe_csr_group_u32.as_ref(),
            KernelId::MoeInt4G128GateUpSwigluCsrBf16 => {
                self.moe_int4_g128_gate_up_swiglu_csr_bf16.as_ref()
            }
            KernelId::MoeInt4G128DownCsrBf16 => self.moe_int4_g128_down_csr_bf16.as_ref(),
            KernelId::MoeWeightedCombineBf16 => self.moe_weighted_combine_bf16.as_ref(),
            KernelId::MoeRouterSoftmaxTopk | KernelId::SampleTopkpDflashF32 => None,
        }
    }
}

/// Dispatches an exact-sized packed scalar byte buffer via `MetalCmdEncoder::dispatch`.
fn dispatch_metal_packed_bytes(
    cmd: &mut MetalCmdEncoder,
    pipe: &MetalPipeline,
    grid: [u32; 3],
    tg: [u32; 3],
    bufs: &[(&MetalBuffer, u64)],
    bytes: &[u8],
) -> Result<()> {
    macro_rules! go {
        ($n:expr) => {{
            let mut arr = [0u8; $n];
            arr.copy_from_slice(bytes);
            cmd.dispatch(
                pipe,
                (grid[0], grid[1], grid[2]),
                (tg[0], tg[1], tg[2]),
                bufs,
                Some(&arr),
            );
        }};
    }
    match bytes.len() {
        0 => cmd.dispatch::<u32>(
            pipe,
            (grid[0], grid[1], grid[2]),
            (tg[0], tg[1], tg[2]),
            bufs,
            None,
        ),
        4 => go!(4),
        8 => go!(8),
        12 => go!(12),
        16 => go!(16),
        20 => go!(20),
        24 => go!(24),
        28 => go!(28),
        32 => go!(32),
        36 => go!(36),
        40 => go!(40),
        44 => go!(44),
        48 => go!(48),
        52 => go!(52),
        56 => go!(56),
        60 => go!(60),
        64 => go!(64),
        n => bail!("unsupported Metal scalar param byte length {n}"),
    }
    Ok(())
}

/// Half-open virtual byte range `[start, end)` inside a shared `MetalBuffer`, used for exact
/// Bernstein-condition (`RAW`/`WAR`/`WAW`) hazard tracking on concurrent Metal 4 command encoders.
#[derive(Clone, Copy)]
struct MetalBufRange {
    start: usize,
    end: usize,
}

impl MetalBufRange {
    #[inline]
    fn from_slice(s: BufSlice<'_, MetalBuffer>) -> Self {
        let base = s.buf.as_bytes().as_ptr() as usize;
        let start = base.saturating_add(s.offset);
        let len = s
            .len
            .unwrap_or_else(|| s.buf.len().saturating_sub(s.offset));
        Self {
            start,
            end: start.saturating_add(len),
        }
    }

    #[inline]
    fn from_buf_offset(buf: &MetalBuffer, offset: u64) -> Self {
        let base = buf.as_bytes().as_ptr() as usize;
        let off = usize::try_from(offset).unwrap_or(0);
        Self {
            start: base.saturating_add(off),
            end: base.saturating_add(buf.len()),
        }
    }

    #[inline]
    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Bitmask of output/mutated buffer slots for canonical [`KernelId`] dispatches.
/// Returns `None` for any kernel not explicitly audited, triggering a conservative full barrier.
const fn kernel_written_buf_mask(id: KernelId) -> Option<u32> {
    match id {
        KernelId::GemmFp8B128Bf16
        | KernelId::GemmInt4G128Bf16
        | KernelId::MoeWeightedCombineBf16
        | KernelId::MoeBf16W1Relu2
        | KernelId::DflyMtpSlotAddBf16
        | KernelId::CompressedIndexerGroupScoreF32 => Some(1 << 3),
        KernelId::BmmStridedBf16
        | KernelId::RmsNormBf16
        | KernelId::SwigluBf16
        | KernelId::AttnSigmoidGateBf16
        | KernelId::MoeRouterGemmBf16F32 => Some(1 << 2),
        KernelId::AddInplaceBf16 | KernelId::MlaSwaTopkI32 | KernelId::IhcPostInjectBf16 => {
            Some(1 << 0)
        }
        KernelId::IndexerTokKAppendF32
        | KernelId::ArgmaxF32
        | KernelId::DflyBuildDraftIdxI32
        | KernelId::Relu2Bf16
        | KernelId::CompressedIndexerSelectTopkI32
        | KernelId::CompressedIndexerExpandGroupsI32 => Some(1 << 1),
        KernelId::CompressedIndexerQRopeF32 | KernelId::MoeRouterGroupTopk => {
            Some((1 << 2) | (1 << 3))
        }
        KernelId::MlaKvRopePrepBf16 => Some((1 << 3) | (1 << 4)),
        KernelId::MlaSparseKvShareAttnSinkBf16
        | KernelId::MoeInt4G128GateUpSwigluBf16
        | KernelId::MoeBf16DownCombine
        | KernelId::MoeNvfp4W1Relu2
        | KernelId::DflyLcEmbedNormConcatBf16 => Some(1 << 4),
        KernelId::CompressedIndexerKeyPoolRopeF32
        | KernelId::MoeInt4G128DownCombineBf16
        | KernelId::MoeNvfp4W2Combine
        | KernelId::DflyLcAddArgmaxConfBf16 => Some(1 << 5),
        KernelId::MoeCsrGroupU32 => Some((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)),
        KernelId::MoeInt4G128GateUpSwigluCsrBf16 | KernelId::MoeInt4G128DownCsrBf16 => Some(1 << 7),
        KernelId::IhcPreMixBf16 => Some((1 << 4) | (1 << 5)),
        KernelId::IhcPostInjectPreMixBf16 => Some((1 << 0) | (1 << 6) | (1 << 7)),
        KernelId::EngramGatedResidualBf16 => Some(1 << 9),
        _ => None,
    }
}

/// Thin Apple Silicon Metal [`DeviceDriver`] owning pipelines and the active command encoder.
pub struct MetalDriver {
    dev: MetalDevice,
    pipes: GenericMetalPipelines,
    ml5: Option<Mistral5MetalOps>,
    dosa: Option<(
        crate::dosa_indexer::metal::MetalDosaIndexerKernels,
        crate::dosa_indexer::metal::MetalDosaScratch,
    )>,
    active_cmd: Option<MetalCmdEncoder>,
    use_concurrent: bool,
    dirty_reads: Vec<MetalBufRange>,
    dirty_writes: Vec<MetalBufRange>,
    dirty_all: bool,
    moe_dn_tmp: Option<MetalBuffer>,
    lc_argmax_part_v: Option<MetalBuffer>,
    lc_argmax_part_i: Option<MetalBuffer>,
    relu2_sparse_enabled: bool,
    relu2_sp_idx: Option<MetalBuffer>,
    relu2_sp_val: Option<MetalBuffer>,
    relu2_sp_cnt: Option<MetalBuffer>,
    relu2_sp_partial: Option<MetalBuffer>,
    op_profile: Option<std::collections::BTreeMap<String, (u64, f64)>>,
}

impl Drop for MetalDriver {
    fn drop(&mut self) {
        // Flush any open command encoder BEFORE `self.dev` drops its underlying Metal device/mutex.
        let _ = self.flush_cmd();
        self.active_cmd = None;
        if let Some(ref map) = self.op_profile
            && !map.is_empty()
        {
            let mut rows: Vec<(&String, u64, f64)> =
                map.iter().map(|(k, &(c, us))| (k, c, us)).collect();
            rows.sort_by(|a, b| b.2.total_cmp(&a.2));
            let total_us: f64 = rows.iter().map(|r| r.2).sum();
            eprintln!(
                "\n=== [SIPHON_METAL_OP_PROFILE] total_gpu={:.2} ms ===",
                total_us * 1e-3
            );
            for (k, c, us) in rows.iter().take(35) {
                eprintln!(
                    "  {k:<54} calls={c:>5}  total={:>8.2} ms  per={:>7.1} us  ({:>5.1}%)",
                    us * 1e-3,
                    us / (*c as f64),
                    100.0 * us / total_us.max(1e-6),
                );
            }
        }
    }
}

impl MetalDriver {
    fn profile_flush(&mut self, label: &str) -> Result<()> {
        if self.op_profile.is_none() {
            return Ok(());
        }
        if let Some(c) = self.active_cmd.take() {
            let gpu_us = c.commit_and_wait_gpu_secs()? * 1.0e6;
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
            if let Some(ref mut map) = self.op_profile {
                let e = map.entry(label.to_owned()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += gpu_us;
            }
        }
        Ok(())
    }
    fn ensure_cmd(&mut self) -> Result<()> {
        if self.active_cmd.is_none() {
            self.active_cmd = Some(if self.use_concurrent {
                self.dev.begin_cmd_concurrent()?
            } else {
                self.dev.begin_cmd()?
            });
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
        }
        Ok(())
    }

    fn cmd(&mut self) -> Result<&mut MetalCmdEncoder> {
        self.ensure_cmd()?;
        Ok(self.active_cmd.as_mut().expect("active_cmd present"))
    }

    /// Inserts a Metal memory barrier iff the upcoming dispatch has a RAW, WAR, or WAW overlap
    /// with active concurrent dispatches, then records its read/write ranges.
    fn prepare_dispatch(
        &mut self,
        reads: &[MetalBufRange],
        writes: &[MetalBufRange],
    ) -> Result<()> {
        self.ensure_cmd()?;
        if !self.use_concurrent {
            return Ok(());
        }
        let hazard = self.dirty_all
            || reads
                .iter()
                .any(|r| self.dirty_writes.iter().any(|w| r.overlaps(*w)))
            || writes
                .iter()
                .any(|w| self.dirty_writes.iter().any(|dw| w.overlaps(*dw)))
            || writes
                .iter()
                .any(|w| self.dirty_reads.iter().any(|dr| w.overlaps(*dr)));
        if hazard {
            if let Some(ref mut cmd) = self.active_cmd {
                cmd.memory_barrier();
            }
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
        }
        self.dirty_reads.extend_from_slice(reads);
        self.dirty_writes.extend_from_slice(writes);
        Ok(())
    }

    /// Conservative barrier before and after unaudited / multi-dispatch helpers.
    fn barrier_all(&mut self) -> Result<()> {
        self.ensure_cmd()?;
        if self.use_concurrent {
            if !self.dirty_reads.is_empty() || !self.dirty_writes.is_empty() || self.dirty_all {
                if let Some(ref mut cmd) = self.active_cmd {
                    cmd.memory_barrier();
                }
                self.dirty_reads.clear();
                self.dirty_writes.clear();
            }
            self.dirty_all = true;
        }
        Ok(())
    }

    fn flush_cmd(&mut self) -> Result<()> {
        if let Some(c) = self.active_cmd.take() {
            c.commit_and_wait()?;
        }
        self.dev.wait_async()?;
        self.dirty_reads.clear();
        self.dirty_writes.clear();
        self.dirty_all = false;
        Ok(())
    }

    fn try_launch_dfly_lc_argmax_fast(
        &mut self,
        args: &KernelArgs<'_, MetalBuffer>,
        bytes: &[u8],
    ) -> Result<bool> {
        if self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_dfly_lc_argmax(bytes))
            .is_none()
        {
            return Ok(false);
        }
        if self.lc_argmax_part_v.is_none() {
            self.lc_argmax_part_v = Some(self.dev.alloc_buffer(64 * 4)?);
        }
        if self.lc_argmax_part_i.is_none() {
            self.lc_argmax_part_i = Some(self.dev.alloc_buffer(64 * 4)?);
        }
        let raw_bufs: Vec<_> = args.bufs().collect();
        let r0 = MetalBufRange::from_slice(raw_bufs[0]);
        let r1 = MetalBufRange::from_slice(raw_bufs[1]);
        let r2 = MetalBufRange::from_slice(raw_bufs[2]);
        let r3 = MetalBufRange::from_slice(raw_bufs[3]);
        let r4 = MetalBufRange::from_slice(raw_bufs[4]);
        let w5 = MetalBufRange::from_slice(raw_bufs[5]);
        let val_rng = MetalBufRange::from_buf_offset(self.lc_argmax_part_v.as_ref().unwrap(), 0);
        let idx_rng = MetalBufRange::from_buf_offset(self.lc_argmax_part_i.as_ref().unwrap(), 0);

        self.prepare_dispatch(&[r0, r1], &[val_rng, idx_rng])?;
        let plan = self
            .pipes
            .dense_moe
            .as_ref()
            .unwrap()
            .select_dfly_lc_argmax(bytes)
            .unwrap();
        let val_ref = self.lc_argmax_part_v.as_ref().unwrap();
        let idx_ref = self.lc_argmax_part_i.as_ref().unwrap();
        let p_bufs = [
            (raw_bufs[0].buf, raw_bufs[0].offset as u64),
            (raw_bufs[1].buf, raw_bufs[1].offset as u64),
            (val_ref, 0),
            (idx_ref, 0),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(cmd, plan.part_pipe, [64, 1, 1], [128, 1, 1], &p_bufs, bytes)?;

        self.prepare_dispatch(&[val_rng, idx_rng, r2, r3, r4], &[w5])?;
        let plan = self
            .pipes
            .dense_moe
            .as_ref()
            .unwrap()
            .select_dfly_lc_argmax(bytes)
            .unwrap();
        let val_ref = self.lc_argmax_part_v.as_ref().unwrap();
        let idx_ref = self.lc_argmax_part_i.as_ref().unwrap();
        let r_bufs = [
            (val_ref, 0),
            (idx_ref, 0),
            (raw_bufs[2].buf, raw_bufs[2].offset as u64),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (raw_bufs[4].buf, raw_bufs[4].offset as u64),
            (raw_bufs[5].buf, raw_bufs[5].offset as u64),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            plan.reduce_pipe,
            [1, 1, 1],
            [128, 1, 1],
            &r_bufs,
            bytes,
        )?;
        if self.op_profile.is_some() {
            self.profile_flush("dfly_lc_argmax_fast_64tg")?;
        }
        Ok(true)
    }

    fn try_launch_moe_dn_per_exp(
        &mut self,
        args: &KernelArgs<'_, MetalBuffer>,
        bytes: &[u8],
    ) -> Result<bool> {
        let Some(tmp_bytes) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_moe_dn_per_exp(bytes).map(|p| p.tmp_bytes))
        else {
            return Ok(false);
        };
        let need_alloc = self.moe_dn_tmp.as_ref().is_none_or(|b| b.len() < tmp_bytes);
        if need_alloc {
            self.moe_dn_tmp = Some(self.dev.alloc_buffer(tmp_bytes.max(4096))?);
        }
        let raw_bufs: Vec<_> = args.bufs().collect();
        let r0 = MetalBufRange::from_slice(raw_bufs[0]);
        let r1 = MetalBufRange::from_slice(raw_bufs[1]);
        let r2 = MetalBufRange::from_slice(raw_bufs[2]);
        let r3 = MetalBufRange::from_slice(raw_bufs[3]);
        let r4 = MetalBufRange::from_slice(raw_bufs[4]);
        let w_y = MetalBufRange::from_slice(raw_bufs[5]);
        let tmp_range = {
            let tmp = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp allocated");
            MetalBufRange::from_buf_offset(tmp, 0)
        };
        self.prepare_dispatch(&[r0, r1, r2, r3], &[tmp_range])?;
        let dn_plan = self
            .pipes
            .dense_moe
            .as_ref()
            .expect("dense_moe present")
            .select_moe_dn_per_exp(bytes)
            .expect("verified per_exp");
        let tmp_ref = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp present");
        let dn_bufs = [
            (raw_bufs[0].buf, raw_bufs[0].offset as u64),
            (raw_bufs[1].buf, raw_bufs[1].offset as u64),
            (raw_bufs[2].buf, raw_bufs[2].offset as u64),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (tmp_ref, 0),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            dn_plan.dn_pipe,
            dn_plan.dn_grid,
            [128, 1, 1],
            &dn_bufs,
            bytes,
        )?;

        self.prepare_dispatch(&[tmp_range, r3, r4], &[w_y])?;
        let comb_plan = self
            .pipes
            .dense_moe
            .as_ref()
            .expect("dense_moe present")
            .select_moe_dn_per_exp(bytes)
            .expect("verified per_exp");
        let tmp_ref = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp present");
        let comb_bufs = [
            (tmp_ref, 0),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (raw_bufs[4].buf, raw_bufs[4].offset as u64),
            (raw_bufs[5].buf, raw_bufs[5].offset as u64),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            comb_plan.combine_pipe,
            comb_plan.combine_grid,
            [128, 1, 1],
            &comb_bufs,
            bytes,
        )?;
        Ok(true)
    }
}

impl DeviceDriver for MetalDriver {
    type Buf = MetalBuffer;
    type VisionSpan = ();

    fn caps(&self) -> DriverCaps {
        DriverCaps {
            backend_name: "generic-metal",
            max_batch_limit: MAX_GENERIC_METAL_BATCH,
            default_prefill_chunk: if self.pipes.is_metal4 {
                DEFAULT_DECODER_METAL4_PREFILL_CHUNK
            } else {
                DEFAULT_DECODER_PREFILL_CHUNK
            },
            per_slot_kv: false,
            min_storage_offset_align: 0,
            allow_gpu_nvfp4_embed: true,
            allow_nvfp4_kv: true,
            allow_none_global_nope_qk: true,
            max_gpu_attn_head_dim: 128,
            gpu_attn_exact_128: true,
            gpu_weighted_qk_norm: true,
            max_attn_splits: 32,
            graph_mode: GraphMode::None,
            max_graph_batch: 0,
            dflash_attn_grid_nq: true,
            dflash_attn_block: 32,
            dflash_gpu_selector: true,
            dflash_deferred_pack: true,
            supports_mistral5: true,
            supports_lora: true,
            min_scratch_bytes: 16,
            supports_fused_nvfp4_residual_add: true,
            require_device_zero: true,
        }
    }

    fn device_name(&self) -> String {
        self.dev.name().clone()
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.dev.alloc_buffer(bytes)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        self.dev.upload_bytes(bytes)
    }

    fn load_dflash_weights(
        &self,
        index: &crate::weight_loader::ShardIndex,
        cfg: &siphon::MuseGlimmerDflashConfig,
    ) -> Result<(
        crate::linear_weights::Dflash2BaseWeights<Self::Buf>,
        Option<(Self::Buf, Self::Buf)>,
    )> {
        let shard_alloc = MetalShardAllocator::new(&self.dev, index);
        let weights = crate::weight_loader::load_dflash2_base_weights(index, &shard_alloc, cfg)?;
        let cb_shape = [cfg.vocab_size, cfg.selector_rank];
        let pred = crate::weight_loader::load_bf16_tensor(
            index,
            &shard_alloc,
            "candidate_selector.predecessor_codebook",
            &cb_shape,
        )?;
        let succ = crate::weight_loader::load_bf16_tensor(
            index,
            &shard_alloc,
            "candidate_selector.successor_codebook",
            &cb_shape,
        )?;
        Ok((weights, Some((pred, succ))))
    }

    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()> {
        self.flush_cmd()?;
        dst.as_bytes_mut()[dst_offset..dst_offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.flush_cmd()?;
        dst.copy_from_slice(&src.as_bytes()[src_offset..src_offset + dst.len()]);
        Ok(())
    }

    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&src.as_bytes()[src_offset..src_offset + dst.len()]);
        Ok(())
    }

    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let r = MetalBufRange::from_slice(BufSlice::range(src, src_offset, bytes));
        let w = MetalBufRange::from_slice(BufSlice::range(dst, dst_offset, bytes));
        self.prepare_dispatch(&[r], &[w])?;
        let cmd = self.cmd()?;
        cmd.copy_buffer(src, src_offset as u64, dst, dst_offset as u64, bytes as u64);
        Ok(())
    }

    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()> {
        self.flush_cmd()?;
        dst.as_bytes_mut()[offset..offset + bytes].fill(0);
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.flush_cmd()
    }

    fn flush_pending_work(&mut self) -> Result<()> {
        self.flush_cmd()
    }

    fn commit_async(&mut self) -> Result<()> {
        if let Some(c) = self.active_cmd.take() {
            c.commit_async()?;
        }
        self.dirty_reads.clear();
        self.dirty_writes.clear();
        self.dirty_all = false;
        Ok(())
    }

    fn copy_htod_disjoint(
        &mut self,
        src: &[u8],
        dst: &mut Self::Buf,
        dst_offset: usize,
    ) -> Result<()> {
        // Unified-memory `StorageModeShared`: safe to write directly into a buffer not touched by
        // any in-flight async command buffer without stalling the GPU!
        dst.as_bytes_mut()[dst_offset..dst_offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn has_kernel(&self, id: KernelId) -> bool {
        self.pipes.resolve(id).is_some()
    }

    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        _shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()> {
        let mut scalar_buf = [0u8; MAX_KERNEL_SCALARS * 4];
        let bytes = args.pack_scalar_bytes(&mut scalar_buf);

        // Two-stage per-expert INT4-G128 M=1 down-proj + BF4 combine (lifts SLC-cold BW from
        // ~262 GB/s serial to ~480–500 GB/s by eliminating the 16-expert serial TG loop).
        if id == KernelId::MoeInt4G128DownCombineBf16
            && args.num_bufs() == 6
            && self.try_launch_moe_dn_per_exp(args, bytes)?
        {
            return Ok(());
        }
        if id == KernelId::DflyLcAddArgmaxConfBf16
            && args.num_bufs() == 6
            && self.try_launch_dfly_lc_argmax_fast(args, bytes)?
        {
            return Ok(());
        }

        let mut bufs = Vec::with_capacity(args.num_bufs().min(MAX_KERNEL_BUFS));
        let mut reads = Vec::with_capacity(args.num_bufs().min(MAX_KERNEL_BUFS));
        let mut writes = Vec::with_capacity(4);
        let write_mask = kernel_written_buf_mask(id);
        for (i, b) in args.bufs().enumerate() {
            bufs.push((b.buf, b.offset as u64));
            let rng = MetalBufRange::from_slice(b);
            if let Some(mask) = write_mask {
                if (mask & (1u32 << i)) != 0 {
                    writes.push(rng);
                    // In-place mutated buffers are also read.
                    if matches!(
                        id,
                        KernelId::AddInplaceBf16
                            | KernelId::IhcPostInjectBf16
                            | KernelId::IhcPostInjectPreMixBf16
                    ) && i == 0
                        || (id == KernelId::EngramGatedResidualBf16 && i == 9)
                    {
                        reads.push(rng);
                    }
                } else {
                    reads.push(rng);
                }
            }
        }
        if write_mask.is_some() {
            self.prepare_dispatch(&reads, &writes)?;
        } else {
            self.barrier_all()?;
        }
        let w_aligned16 = bufs.get(1).is_some_and(|&(b, off)| {
            (b.as_bytes().as_ptr() as usize)
                .wrapping_add(off as usize)
                .is_multiple_of(16)
        });
        let (pipe, eff_grid, eff_block) = if let Some(ov) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_kernel_override(id, grid, bytes, w_aligned16))
        {
            ov
        } else {
            let p = self
                .pipes
                .resolve(id)
                .with_context(|| format!("missing compiled Metal pipeline `{}`", id.name()))?;
            (p, grid, block)
        };
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(cmd, pipe, eff_grid, eff_block, &bufs, bytes)?;
        if self.op_profile.is_some() {
            let m_tag = if bytes.len() >= 4 {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            } else {
                0
            };
            let label = format!(
                "{}[p0={m_tag},g={}x{}]",
                id.name(),
                eff_grid[0],
                eff_grid[1]
            );
            self.profile_flush(&label)?;
        }
        Ok(())
    }

    fn attn_launch_geometry(
        &self,
        id: KernelId,
        n_q: usize,
        n_kv: usize,
        rows: usize,
        n_splits: u32,
    ) -> ([u32; 3], [u32; 3]) {
        let is_m4 = self.pipes.is_metal4;
        match id {
            KernelId::GqaAttnBf16 => (
                [n_kv as u32, (rows as u32).div_ceil(2), 1],
                [if is_m4 { 64 } else { 128 }, 1, 1],
            ),
            KernelId::GqaAttnBf16Splitk | KernelId::GqaAttnNvfp4Splitk => {
                let y = if is_m4 && rows >= 4 {
                    (rows as u32).div_ceil(4)
                } else {
                    rows as u32
                };
                ([n_kv as u32, y, n_splits], [128, 1, 1])
            }
            KernelId::GqaAttnBf16Batched => ([n_kv as u32, rows as u32, 1], [256, 1, 1]),
            KernelId::GqaAttnBf16BatchedSplitk | KernelId::GqaAttnNvfp4SplitkBatched => {
                ([n_kv as u32, rows as u32, n_splits], [128, 1, 1])
            }
            KernelId::GqaAttnSplitkReduce => ([n_q as u32, rows as u32, 1], [32, 1, 1]),
            _ => ([n_q as u32, rows as u32, 1], [128, 1, 1]),
        }
    }

    fn choose_attn_splits(&self, eff_kv: usize, rows: usize) -> u32 {
        choose_attn_splits_metal(eff_kv, rows)
    }

    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        match w {
            LinearWeight::Nvfp4(nv) => self.linear_nvfp4(x, nv, y, m, add_residual, ctx),
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                self.gemm_bf16(x, BufSlice::full(buf), y, m, *out_dim, *in_dim)?;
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
                "MetalDecoderBackend currently executes NVFP4, BF16, FP8-B128, and INT4-G128 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn supports_relu2_sparse_colmajor(&self) -> bool {
        self.relu2_sparse_enabled && self.pipes.dense_moe.is_some()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "3-stage Metal 4 ReLU2 sparse compact -> Split-K GEMV -> reduce with Bernstein hazard tracking"
    )]
    fn linear_relu2_sparse_colmajor(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_kn: &Self::Buf,
        int8_scales: Option<&Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SparseSplitKParams {
            n: u32,
            k: u32,
            splits: u32,
        }
        if !self.relu2_sparse_enabled || !n.is_multiple_of(4) || n < 256 || k < 256 {
            return Ok(false);
        }
        if self.pipes.dense_moe.is_none() {
            return Ok(false);
        }
        let splits = 16usize;
        let need_idx = k * 4;
        if self
            .relu2_sp_idx
            .as_ref()
            .is_none_or(|b| b.len() < need_idx)
        {
            self.relu2_sp_idx = Some(self.dev.alloc_buffer(need_idx.next_power_of_two())?);
        }
        let need_val = k * 2;
        if self
            .relu2_sp_val
            .as_ref()
            .is_none_or(|b| b.len() < need_val)
        {
            self.relu2_sp_val = Some(self.dev.alloc_buffer(need_val.next_power_of_two())?);
        }
        if self.relu2_sp_cnt.is_none() {
            self.relu2_sp_cnt = Some(self.dev.alloc_buffer(16)?);
        }
        let need_part = splits * n * 4;
        if self
            .relu2_sp_partial
            .as_ref()
            .is_none_or(|b| b.len() < need_part)
        {
            self.relu2_sp_partial = Some(self.dev.alloc_buffer(need_part.next_power_of_two())?);
        }

        let rx = MetalBufRange::from_slice(x);
        let rw = MetalBufRange::from_buf_offset(w_kn, 0);
        let wy = MetalBufRange::from_slice(y);
        let r_idx = MetalBufRange::from_buf_offset(self.relu2_sp_idx.as_ref().unwrap(), 0);
        let r_val = MetalBufRange::from_buf_offset(self.relu2_sp_val.as_ref().unwrap(), 0);
        let r_cnt = MetalBufRange::from_buf_offset(self.relu2_sp_cnt.as_ref().unwrap(), 0);
        let r_part = MetalBufRange::from_buf_offset(self.relu2_sp_partial.as_ref().unwrap(), 0);

        // Stage 1: Compact nonzero ReLU² activations (1 TG, 256 threads, zero global atomics).
        self.prepare_dispatch(&[rx], &[r_idx, r_val, r_cnt])?;
        {
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let idx_b = self.relu2_sp_idx.as_ref().unwrap();
            let val_b = self.relu2_sp_val.as_ref().unwrap();
            let cnt_b = self.relu2_sp_cnt.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            let k32 = k as u32;
            metal_dispatch(
                cmd,
                &dm.relu2_compact_nz,
                [1, 1, 1],
                [256, 1, 1],
                &[(x.buf, x.offset as u64), (idx_b, 0), (val_b, 0), (cnt_b, 0)],
                &k32,
            );
        }

        // Stage 2: Split-K Column-Major Active-K GEMV over ONLY nonzero K rows.
        let sp = SparseSplitKParams {
            n: n as u32,
            k: k as u32,
            splits: splits as u32,
        };
        self.prepare_dispatch(&[r_idx, r_val, r_cnt, rw], &[r_part])?;
        {
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let idx_b = self.relu2_sp_idx.as_ref().unwrap();
            let val_b = self.relu2_sp_val.as_ref().unwrap();
            let cnt_b = self.relu2_sp_cnt.as_ref().unwrap();
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let pipe = if int8_scales.is_some() {
                &dm.gemv_int8_colmajor_sparse
            } else {
                &dm.gemv_bf16_colmajor_sparse
            };
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                pipe,
                [(n as u32).div_ceil(256), splits as u32, 1],
                [64, 1, 1],
                &[(idx_b, 0), (val_b, 0), (cnt_b, 0), (w_kn, 0), (part_b, 0)],
                &sp,
            );
        }

        // Stage 3: Vectorized Split-K reduction -> BF16 (with optional per-row INT8 scale).
        if let Some(sc_b) = int8_scales {
            let r_sc = MetalBufRange::from_buf_offset(sc_b, 0);
            self.prepare_dispatch(&[r_part, r_sc], &[wy])?;
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                &dm.sparse_splitk_reduce_int8_bf16,
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                &[(part_b, 0), (sc_b, 0), (y.buf, y.offset as u64)],
                &sp,
            );
        } else {
            self.prepare_dispatch(&[r_part], &[wy])?;
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                &dm.sparse_splitk_reduce_bf16,
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                &[(part_b, 0), (y.buf, y.offset as u64)],
                &sp,
            );
        }
        Ok(true)
    }

    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        let rx = MetalBufRange::from_slice(x);
        let wy = MetalBufRange::from_slice(y);
        if add_residual {
            self.prepare_dispatch(&[rx, wy], &[wy])?;
        } else {
            self.prepare_dispatch(&[rx], &[wy])?;
        }
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        debug_assert_eq!(x.offset, 0);
        debug_assert_eq!(y.offset, 0);
        dispatch_nvfp4_linear_ex(cmd, nvfp4, is_m4, x.buf, w, y.buf, m, add_residual);
        Ok(add_residual)
    }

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
            true,
            LinearWeight::Nvfp4(qp),
            LinearWeight::Nvfp4(kp),
            LinearWeight::Nvfp4(vp),
            Some(LinearWeight::Nvfp4(gp)),
        ) = (self.pipes.nvfp4.is_some(), wq, wk, wv, wg)
        {
            self.prepare_dispatch(
                &[MetalBufRange::from_slice(x)],
                &[
                    MetalBufRange::from_slice(q_out),
                    MetalBufRange::from_slice(k_out),
                    MetalBufRange::from_slice(v_out),
                    MetalBufRange::from_slice(g_out),
                ],
            )?;
            let nvfp4 = self.pipes.nvfp4.as_ref().expect("nvfp4 present");
            let is_m4 = self.pipes.is_metal4;
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            dispatch_nvfp4_qkvg(
                cmd, nvfp4, is_m4, x.buf, qp, kp, vp, gp, q_out.buf, k_out.buf, v_out.buf,
                g_out.buf, m,
            );
            return Ok(());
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
        _ctx: LinearCtx,
    ) -> Result<()> {
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[
                MetalBufRange::from_slice(q_out),
                MetalBufRange::from_slice(k_out),
                MetalBufRange::from_slice(v_out),
            ],
        )?;
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for QKV")?;
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        let (n_q, n_kv) = (wq.out_dim as u32, wk.out_dim as u32);
        let (grid_x, tg_x) = if is_m4 {
            (n_q.div_ceil(16) + n_kv.div_ceil(16) * 2, 256)
        } else {
            ((n_q + n_kv * 2).div_ceil(32), 128)
        };
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4_qkvg,
            [grid_x, (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &[
                (x.buf, x.offset as u64),
                (&wq.w_u8, 0),
                (&wq.sc_u8, 0),
                (&wk.w_u8, 0),
                (&wk.sc_u8, 0),
                (&wv.w_u8, 0),
                (&wv.sc_u8, 0),
                (&wq.w_u8, 0),
                (&wq.sc_u8, 0),
                (q_out.buf, q_out.offset as u64),
                (k_out.buf, k_out.offset as u64),
                (v_out.buf, v_out.offset as u64),
                (q_out.buf, q_out.offset as u64),
            ],
            &GemmQkvgParams {
                gs2_q: wq.gs2,
                gs2_k: wk.gs2,
                gs2_v: wv.gs2,
                gs2_g: wq.gs2,
                m: m as u32,
                n_q,
                n_kv,
                k: wq.in_dim as u32,
            },
        );
        Ok(())
    }

    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        if self.pipes.nvfp4.is_none() {
            return Ok(false);
        }
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[MetalBufRange::from_slice(out)],
        )?;
        let nvfp4 = self.pipes.nvfp4.as_ref().expect("nvfp4 present");
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_nvfp4_gate_up_swiglu(cmd, nvfp4, is_m4, x.buf, w_gate, w_up, out.buf, m);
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
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[MetalBufRange::from_slice(logits_f32)],
        )?;
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for NVFP4 lm_head")?;
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        if x.offset == 0 && logits_f32.offset == 0 {
            dispatch_nvfp4_lm_head(
                cmd,
                nvfp4,
                is_m4,
                x.buf,
                w,
                logits_f32.buf,
                m,
                vocab,
                hidden,
                out_mul,
                softcap,
            );
        } else {
            // Offset-aware fallback (used when `skip_final_norm` slices last row of `residual`).
            let lm_params = crate::metal::canonical::LmHeadParams {
                gs2: w.gs2,
                out_mul,
                softcap,
                m: m as u32,
                vocab: vocab as u32,
                k: hidden as u32,
            };
            let (grid, tg) = if m == 1 {
                ([(vocab as u32).div_ceil(8), 1, 1], [128, 1, 1])
            } else {
                (
                    [(vocab as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
                    [128, 1, 1],
                )
            };
            metal_dispatch(
                cmd,
                &nvfp4.lm_head_nvfp4,
                grid,
                tg,
                &[
                    (x.buf, x.offset as u64),
                    (&w.w_u8, 0),
                    (&w.sc_u8, 0),
                    (logits_f32.buf, logits_f32.offset as u64),
                ],
                &lm_params,
            );
        }
        Ok(())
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
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x), MetalBufRange::from_slice(w)],
            &[MetalBufRange::from_slice(y)],
        )?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        let bufs = [
            (x.buf, x.offset as u64),
            (w.buf, w.offset as u64),
            (y.buf, y.offset as u64),
        ];
        let params = GemmBf16Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if let Some((pipe, grid)) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_bf16(m, n, k))
        {
            metal_dispatch(cmd, pipe, grid, [128, 1, 1], &bufs, &params);
            if self.op_profile.is_some() {
                self.profile_flush(&format!("gemm_bf16_fast[m={m},{n}x{k}]"))?;
            }
            return Ok(());
        }
        if let Some(ref df) = self.pipes.dflash
            && m > 1
            && m <= 16
            && n <= 2048
            && k >= 1024
        {
            metal_dispatch(
                cmd,
                &df.gemm_bf16_small_n,
                [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
                [256, 1, 1],
                &bufs,
                &params,
            );
            return Ok(());
        }
        let gemm = self
            .pipes
            .gemm_bf16
            .as_ref()
            .or_else(|| self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16))
            .context("BF16 canonical GEMM pipeline compiled")?;
        let (grid_x, grid_y) = if m == 1 {
            ((n as u32).div_ceil(4), 1)
        } else if m <= 16 && n <= 512 && k >= 1024 {
            (n as u32, m as u32)
        } else {
            ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
        };
        metal_dispatch(cmd, gemm, [grid_x, grid_y, 1], [128, 1, 1], &bufs, &params);
        Ok(())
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
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x), MetalBufRange::from_slice(w)],
            &[MetalBufRange::from_slice(y)],
        )?;
        if let Some((pipe, grid)) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_bf16(m, n, k))
        {
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                pipe,
                grid,
                [128, 1, 1],
                &[
                    (x.buf, x.offset as u64),
                    (w.buf, w.offset as u64),
                    (y.buf, y.offset as u64),
                ],
                &GemmBf16Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
            );
            return Ok(());
        }
        let gemm = self
            .pipes
            .gemm_bf16
            .as_ref()
            .or_else(|| self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16))
            .context("BF16 canonical GEMM pipeline compiled")?;
        let small = self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16_small_n);
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        if x.offset == 0 && w.offset == 0 && y.offset == 0 {
            dispatch_bf16_gemm(cmd, gemm, small, x.buf, w.buf, y.buf, m, n, k);
        } else {
            let (grid_x, grid_y) = if m == 1 {
                ((n as u32).div_ceil(4), 1)
            } else if m <= 16 && n <= 512 && k >= 1024 {
                (n as u32, m as u32)
            } else {
                ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
            };
            metal_dispatch(
                cmd,
                gemm,
                [grid_x, grid_y, 1],
                [128, 1, 1],
                &[
                    (x.buf, x.offset as u64),
                    (w.buf, w.offset as u64),
                    (y.buf, y.offset as u64),
                ],
                &GemmBf16Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
            );
        }
        Ok(())
    }

    fn mistral5_wide_residual(&mut self, args: WideResidualArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("wide-residual layer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_wide_residual(
            cmd,
            args.streams,
            0,
            args.sub_out1,
            args.sub_out2,
            args.norm1_w,
            args.out1,
            args.norm2_w,
            args.out2,
            args.num_tokens,
            args.dim,
            args.num_streams,
            args.flags,
            args.eps,
            args.max_forget,
            args.write_logit,
            args.retention_logit,
            args.read1_logit,
            args.read2_logit,
        );
        Ok(())
    }

    fn mistral5_clamped_relu2_inplace(
        &mut self,
        buf: &Self::Buf,
        n_elems: u32,
        clamp_scale: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("clamped ReLU² requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_clamped_relu2_inplace(cmd, buf, n_elems, clamp_scale);
        Ok(())
    }

    fn mistral5_gdp_slice(&mut self, args: GdpSliceArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("GDP mixer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_gdp_slice(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.db_buf,
            args.db_off as u64,
            args.conv_w,
            args.a_log,
            args.dt_bias,
            args.o_norm_w,
            args.conv_state,
            args.conv_state_off as u64,
            args.ssm_state,
            args.ssm_state_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.n_v_heads,
            args.qk_head_dim,
            args.v_head_dim,
            args.num_householder,
            args.conv_dim,
            args.qkv_stride,
            args.db_stride,
            args.eps,
        );
        Ok(())
    }

    fn mistral5_layernorm(
        &mut self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        y: &Self::Buf,
        num_tokens: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("DSA layernorm requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_layernorm(cmd, x, 0, w, b, y, 0, num_tokens, dim, eps);
        Ok(())
    }

    fn mistral5_dsa_slice(&mut self, args: DsaSliceArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("DSA mixer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_dsa_kv_append(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            args.kv_base as u64,
            args.kv_v,
            args.kv_base as u64,
            args.num_tokens,
            args.pos0,
            args.head_dim,
            args.qkv_stride,
            args.q_w,
            args.q_w + args.kv_w,
        );
        cmd.memory_barrier();
        if let (
            Some((idx_q, idx_q_off)),
            Some((idx_kw, idx_kw_off)),
            Some(kn_w),
            Some(kn_b),
            Some((idx_k, idx_k_base)),
            Some(idx_scores),
        ) = (
            args.idx_q,
            args.idx_kw,
            args.idx_k_norm_w,
            args.idx_k_norm_b,
            args.idx_k_cache,
            args.idx_scores,
        ) {
            ml5.encode_dsa_idx_k_append(
                cmd,
                idx_kw,
                idx_kw_off as u64,
                kn_w,
                kn_b,
                idx_k,
                idx_k_base as u64,
                args.num_tokens,
                args.pos0,
                args.idx_dim,
                args.kw_stride,
                1e-6,
            );
            cmd.memory_barrier();
            if args.pos0 + args.num_tokens > args.top_k {
                ml5.encode_dsa_indexer_topk(
                    cmd,
                    idx_q,
                    idx_q_off as u64,
                    idx_kw,
                    idx_kw_off as u64,
                    idx_k,
                    idx_k_base as u64,
                    idx_scores,
                    args.topk_buf,
                    args.topk_off as u64,
                    args.num_tokens,
                    args.pos0,
                    args.idx_heads,
                    args.idx_dim,
                    args.top_k,
                    args.capacity,
                );
                cmd.memory_barrier();
            }
        }
        ml5.encode_dsa_mqa_attention(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            args.kv_base as u64,
            args.kv_v,
            args.kv_base as u64,
            args.topk_buf,
            args.topk_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.pos0,
            args.n_q,
            args.head_dim,
            args.qkv_stride,
            args.eff_topk,
        );
        Ok(())
    }

    fn mistral5_moe_nvfp4_w1_clamped(
        &mut self,
        x: &Self::Buf,
        topk_ids: &Self::Buf,
        w_u8: &Self::Buf,
        sc_u8: &Self::Buf,
        out: &Self::Buf,
        num_tokens: u32,
        topk: u32,
        latent_dim: u32,
        hidden_dim: u32,
        global_scale: f32,
        clamp_scale: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("clamped NVFP4 MoE requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_moe_nvfp4_w1_clamped(
            cmd,
            x,
            topk_ids,
            w_u8,
            sc_u8,
            out,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
        );
        Ok(())
    }

    fn supports_dosa_compressed_f32(&self) -> bool {
        true
    }

    fn dosa_compressed_indexer_f32(
        &mut self,
        q_f32: BufSlice<'_, Self::Buf>,
        k_grp_f32: BufSlice<'_, Self::Buf>,
        w_f32: BufSlice<'_, Self::Buf>,
        out_group_ids: BufSlice<'_, Self::Buf>,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        n_groups: usize,
        start_pos: usize,
        kpool: usize,
        prior_group_budget: usize,
        weights_scale: f32,
        cfg: &crate::dosa_indexer::DosaIndexerConfig,
    ) -> Result<()> {
        if self.dosa.is_none() {
            let kernels = crate::dosa_indexer::metal::MetalDosaIndexerKernels::compile(&self.dev)?;
            let scratch = crate::dosa_indexer::metal::MetalDosaScratch::empty(&self.dev)?;
            self.dosa = Some((kernels, scratch));
        }
        let (_kernels, scratch) = self.dosa.as_mut().expect("dosa initialized");
        scratch.ensure(
            &self.dev,
            seq_len,
            head_dim,
            n_groups,
            prior_group_budget,
            cfg,
        )?;
        self.barrier_all()?;
        let (kernels, scratch) = self.dosa.as_mut().expect("dosa initialized");
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        kernels.dispatch_compressed_f32(
            cmd,
            scratch,
            (q_f32.buf, q_f32.offset as u64),
            (k_grp_f32.buf, k_grp_f32.offset as u64),
            (w_f32.buf, w_f32.offset as u64),
            (out_group_ids.buf, out_group_ids.offset as u64),
            seq_len,
            n_heads,
            head_dim,
            n_groups,
            start_pos,
            kpool,
            prior_group_budget,
            weights_scale,
            cfg,
        );
        cmd.memory_barrier();
        Ok(())
    }
}

/// Live Apple Silicon Metal backend for [`GenericDecoderEngine`].
pub type MetalDecoderBackend = LaminarDecoderBackend<MetalDriver>;

/// Complete Apple Silicon Metal runtime for any generic [`DecoderArchSpec`] checkpoint.
pub type GenericMetalDecoderModel =
    GenericDecoderEngine<super::HybridDecoderBackend<MetalDecoderBackend>>;

impl GenericMetalDecoderModel {
    /// Auto-detects `config.json`, loads weights with BF16 KV and no external drafter, and
    /// constructs a ready-to-run [`GenericMetalDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json`, loads weights, hybrid BF16/NVFP4 KV caches, and optional
    /// `DFlash-2` drafter according to `opts`, returning a [`GenericMetalDecoderModel`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        if let Ok(spec) = DecoderArchSpec::from_hf_config_json(dir)
            && super::Dsv41GenericBackend::is_deepseek_v41(&spec)
        {
            let dsv = super::Dsv41GenericBackend::load_metal(dir, spec, opts)?;
            let cap = dsv.capacity();
            let max_chunk = dsv.max_chunk();
            return Self::from_backend(
                super::HybridDecoderBackend::DeepSeekV41(Box::new(dsv)),
                cap,
                max_batch,
                max_chunk,
            );
        }
        let backend = MetalDecoderBackend::load_with_options(dir, opts)?;
        let cap = backend.capacity();
        let max_chunk = backend.max_chunk();
        Self::from_backend(
            super::HybridDecoderBackend::Native(backend),
            cap,
            max_batch,
            max_chunk,
        )
    }
}

impl MetalDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with BF16 KV cache.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with explicit KV cache
    /// precision and optional `DFlash-2` speculative drafter.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = MetalDevice::system_default()?;
        let (loaded, nocopy_gib) =
            if siphon::http_client::RemoteHttpClient::from_path(model_dir).is_some() {
                let loaded = load_stage_checkpoint(
                    model_dir,
                    opts,
                    &dev,
                    siphon::arch_spec::TpShard::NONE,
                    true,
                    true,
                    true,
                    true,
                    true,
                    "MetalDecoderBackend",
                    &[],
                )?;
                (loaded, 0.0)
            } else {
                let index_for_alloc = crate::weight_loader::ShardIndex::open(model_dir)?;
                let shard_alloc = MetalShardAllocator::new(&dev, &index_for_alloc);
                let loaded = load_stage_checkpoint(
                    model_dir,
                    opts,
                    &shard_alloc,
                    siphon::arch_spec::TpShard::NONE,
                    true,
                    true,
                    true,
                    true,
                    true,
                    "MetalDecoderBackend",
                    &[],
                )?;
                let nocopy_gib = shard_alloc.nocopy_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
                (loaded, nocopy_gib)
            };
        let pipes = GenericMetalPipelines::compile(&dev, &loaded.bundle_spec)?;
        let ml5 = if loaded.dims.has_mistral5_ops() {
            Some(Mistral5MetalOps::compile(&dev)?)
        } else {
            None
        };
        eprintln!(
            "[generic-metal] compiled MSL (metal4={}, archive_hit={}, {:.2}s, zero-copy mmap={:.2} GiB)",
            pipes.is_metal4, pipes.archive_hit, pipes.compile_secs, nocopy_gib
        );
        let use_concurrent = std::env::var("SIPHON_METAL_SERIAL").as_deref() != Ok("1");
        let driver = MetalDriver {
            dev,
            pipes,
            ml5,
            dosa: None,
            active_cmd: None,
            use_concurrent,
            dirty_reads: Vec::with_capacity(64),
            dirty_writes: Vec::with_capacity(16),
            dirty_all: false,
            moe_dn_tmp: None,
            lc_argmax_part_v: None,
            lc_argmax_part_i: None,
            relu2_sparse_enabled: std::env::var("SIPHON_EXPERIMENTAL_RELU2_SPARSE").as_deref()
                == Ok("1"),
            relu2_sp_idx: None,
            relu2_sp_val: None,
            relu2_sp_cnt: None,
            relu2_sp_partial: None,
            op_profile: (std::env::var("SIPHON_METAL_OP_PROFILE").as_deref() == Ok("1"))
                .then(std::collections::BTreeMap::new),
        };
        Self::assemble(driver, loaded, opts, t0)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use siphon::{BatchModel as _, DecoderArchSpec, DecoderKvMode, SamplingParams};
    use siphon_kernels::{
        CanonicalKvPrecision, canonical_bundle_spec_for_generic_decoder,
        canonical_bundle_spec_for_generic_decoder_with_options,
    };

    use super::*;
    use crate::host_sampling::sample_logits_host;

    #[test]
    fn canonical_metal_pipelines_compile_minimal_for_llama3_gemma3_qwen3_and_muse_glimmer() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let models = [
            (
                "llama3",
                r#"{"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"rms_norm_eps":1e-5,"rope_theta":500000.0}"#,
            ),
            (
                "gemma3",
                r#"{"model_type":"gemma3_text","hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":262208,"sliding_window":1024,"sliding_window_pattern":6}"#,
            ),
            (
                "qwen3",
                r#"{"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936}"#,
            ),
        ];

        for (name, json) in models {
            let spec = DecoderArchSpec::from_hf_config_str(json)
                .unwrap_or_else(|e| panic!("parse {name}: {e}"));
            let bf16_spec = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
            let bf16_names = bf16_spec.selected_kernel_names();
            assert_eq!(bf16_names.len(), 10);
            assert!(
                bf16_names
                    .iter()
                    .all(|k| !k.contains("dflash") && !k.contains("moe"))
            );
            let bf16_pipes = GenericMetalPipelines::compile(&dev, &bf16_spec)
                .unwrap_or_else(|e| panic!("compile {name} BF16 canonical MSL: {e}"));
            assert!(bf16_pipes.gemm_bf16.is_some());
            assert!(bf16_pipes.nvfp4.is_none());
            assert!(bf16_pipes.dflash.is_none());
        }

        let llama = DecoderArchSpec::from_hf_config_str(models[0].1).unwrap();
        let nvfp4_spec = canonical_bundle_spec_for_generic_decoder(&llama, true, false);
        assert_eq!(nvfp4_spec.selected_kernel_names().len(), 18);
        let nvfp4_pipes = GenericMetalPipelines::compile(&dev, &nvfp4_spec)
            .expect("compile Llama 3 NVFP4 canonical MSL");
        assert!(nvfp4_pipes.nvfp4.is_some());
        assert!(nvfp4_pipes.gemm_bf16.is_none());

        let mg = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mg_target = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            false,
        );
        assert_eq!(mg_target.selected_kernel_names().len(), 28);
        let mg_target_pipes = GenericMetalPipelines::compile(&dev, &mg_target)
            .expect("compile Muse Glimmer 28-kernel target canonical MSL");
        assert!(mg_target_pipes.dflash.is_none());
        assert!(mg_target_pipes.gqa_attn_nvfp4_splitk_batched.is_some());

        let mg_dflash = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            true,
        );
        assert_eq!(mg_dflash.selected_kernel_names().len(), 37);
        let mg_dflash_pipes = GenericMetalPipelines::compile(&dev, &mg_dflash)
            .expect("compile Muse Glimmer 37-kernel target+DFlash canonical MSL");
        assert!(mg_dflash_pipes.dflash.is_some());
    }

    #[test]
    #[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (SIPHON_MODEL)"]
    fn prefix_cache_savepoints_and_batch_parity_on_metal() -> Result<()> {
        let model_dir = std::env::var("SIPHON_MODEL").map_or_else(
            |_| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("models/Muse-Glimmer-1.5-30B-NVFP4")
            },
            PathBuf::from,
        );
        let mut model = GenericMetalDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 4096,
                max_batch: 2,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: None,
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
            },
        )?;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        let p1: Vec<u32> = (100..140).collect();
        let r1 = model.prefill_slot_cached(0, &p1, &p1, &[], &[24], greedy)?;
        assert_eq!(r1.cached_tokens, 0);

        let mut p2 = p1.clone();
        p2.extend(200..216);
        let r2 = model.prefill_slot_cached(0, &p2, &p2, &[], &[24, 40], greedy)?;
        assert_eq!(r2.cached_tokens, p1.len());

        let mut p3 = p1[..24].to_vec();
        p3.extend(300..312);
        let r3 = model.prefill_slot_cached(0, &p3, &p3, &[], &[], greedy)?;
        assert_eq!(r3.cached_tokens, 24);

        model.reset();
        let cold_logits = model.prefill(&p3)?;
        let mut rng = 42u64;
        let cold_tok = sample_logits_host(&cold_logits, &greedy, &mut rng);
        assert_eq!(r3.first_token, cold_tok);

        eprintln!(
            "[prefix-cache-metal] PASS: turn1_cached={} turn2_cached={} turn3_savepoint_cached={} tok_match={}=={}",
            r1.cached_tokens, r2.cached_tokens, r3.cached_tokens, r3.first_token, cold_tok
        );
        Ok(())
    }
}
