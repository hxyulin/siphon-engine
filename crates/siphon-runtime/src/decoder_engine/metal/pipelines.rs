//! Canonical Apple Silicon Metal pipeline compilation, parallel PSO batching, and
//! `SIPHON_METAL_JIT_DIR` hot-swap override loader.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use siphon_kernels::{
    CanonicalBundleSpec, CanonicalWeightPrecision, emit_canonical_decoder_metal_source,
    lower_lam_file_to_metal,
};

use super::super::{
    driver::KernelId,
    metal_dense_moe::{DenseBf16MetalPipelines, DenseMoeMetalPipelines},
};
use crate::metal::{MetalDevice, MetalLibrary, MetalPipeline, canonical::Nvfp4LinearPipelines};

/// Environment variable pointing to a directory of per-kernel `<entry_symbol>.metal` or
/// `<entry_symbol>.lam` overrides (e.g. produced by `laminar jit --arch metal --out-dir <dir>`)
/// for instant hot-swapping on Apple Silicon Metal.
pub const ENV_METAL_JIT_DIR: &str = "SIPHON_METAL_JIT_DIR";

enum MetalJitSource {
    Metal(PathBuf),
    Lam(PathBuf),
}

/// Scanned `SIPHON_METAL_JIT_DIR` override registry applied during PSO batch compilation.
pub(in super::super) struct MetalJitOverrides {
    entries: BTreeMap<String, MetalJitSource>,
    swapped: Mutex<Vec<String>>,
}

impl MetalJitOverrides {
    pub(super) fn load_from_dir(dir: &Path) -> Result<Self> {
        ensure!(
            dir.is_dir(),
            "{ENV_METAL_JIT_DIR} points to `{}` which is not an existing directory",
            dir.display()
        );
        let mut entries: BTreeMap<String, MetalJitSource> = BTreeMap::new();
        for entry in std::fs::read_dir(dir)
            .with_context(|| format!("scanning {ENV_METAL_JIT_DIR} `{}`", dir.display()))?
        {
            let path = entry?.path();
            if !path.is_file() {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Skip hidden/atomic temporary files (e.g. `.foo.metal.tmp.<pid>`).
            if file_name.starts_with('.') {
                continue;
            }
            let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if ext.eq_ignore_ascii_case("metal") {
                // `.metal` takes precedence over `.lam` when both exist.
                entries.insert(stem.to_owned(), MetalJitSource::Metal(path));
            } else if ext.eq_ignore_ascii_case("lam") {
                entries
                    .entry(stem.to_owned())
                    .or_insert_with(|| MetalJitSource::Lam(path));
            }
        }
        Ok(Self {
            entries,
            swapped: Mutex::new(Vec::new()),
        })
    }

    fn compile_override_pso(
        &self,
        dev: &MetalDevice,
        symbol: &str,
        max_tg: u32,
        imm: u32,
    ) -> Result<Option<MetalPipeline>> {
        let Some(src_kind) = self.entries.get(symbol) else {
            return Ok(None);
        };
        let (msl, path) = match src_kind {
            MetalJitSource::Metal(p) => {
                let s = std::fs::read_to_string(p)
                    .with_context(|| format!("reading Metal JIT override `{}`", p.display()))?;
                (s, p)
            }
            MetalJitSource::Lam(p) => {
                let s = lower_lam_file_to_metal(p, symbol).with_context(|| {
                    format!(
                        "lowering .lam JIT override `{}` for `{symbol}`",
                        p.display()
                    )
                })?;
                (s, p)
            }
        };
        let ov_lib = dev.compile_source(&msl).with_context(|| {
            format!(
                "compiling Metal JIT override `{symbol}` from {}",
                path.display()
            )
        })?;
        let pipe = dev
            .create_pipeline_with_opts(&ov_lib, symbol, true, max_tg, imm, &[])
            .with_context(|| {
                format!(
                    "creating Metal PSO for hot-swapped `{symbol}` from {}",
                    path.display()
                )
            })?;
        self.swapped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(symbol.to_owned());
        Ok(Some(pipe))
    }

    pub(super) fn take_swapped(&self) -> Vec<String> {
        let mut guard = self
            .swapped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = std::mem::take(&mut *guard);
        out.sort();
        out.dedup();
        out
    }
}

/// Canonical `laminar_*` Metal compute pipelines required by an attached `DFlash-2` drafter.
pub(super) struct DflashMetalPipelines {
    pub(super) gemm_bf16: MetalPipeline,
    pub(super) gemm_bf16_small_n: MetalPipeline,
    pub(super) dflash_qk_norm_rope_kv: MetalPipeline,
    pub(super) dflash_conv_apply: MetalPipeline,
    pub(super) dflash_attn_bf16: MetalPipeline,
    pub(super) dflash_topk_vocab: MetalPipeline,
    pub(super) dflash_selector_score: MetalPipeline,
    pub(super) dflash_pack_taps: MetalPipeline,
}

impl DflashMetalPipelines {
    fn compile(
        dev: &MetalDevice,
        lib: &MetalLibrary,
        jit: Option<&MetalJitOverrides>,
    ) -> Result<Self> {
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
        let mut iter = compile_metal_pso_batch(dev, lib, &specs, jit)?.into_iter();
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

fn compile_one_pso(
    dev: &MetalDevice,
    lib: &MetalLibrary,
    name: &str,
    max_tg: u32,
    imm: u32,
    jit: Option<&MetalJitOverrides>,
) -> Result<MetalPipeline> {
    if let Some(ov) = jit
        && let Some(pipe) = ov.compile_override_pso(dev, name, max_tg, imm)?
    {
        return Ok(pipe);
    }
    dev.create_pipeline_with_opts(lib, name, true, max_tg, imm, &[])
}

pub(in super::super) fn compile_metal_pso_batch(
    dev: &MetalDevice,
    lib: &MetalLibrary,
    specs: &[(&str, u32, u32)],
    jit: Option<&MetalJitOverrides>,
) -> Result<Vec<MetalPipeline>> {
    if (lib.archive_loaded() && jit.is_none()) || specs.len() <= 2 {
        return specs
            .iter()
            .map(|&(name, max_tg, imm)| compile_one_pso(dev, lib, name, max_tg, imm, jit))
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
                            compile_one_pso(dev, lib, name, max_tg, imm, jit)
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

pub(super) struct GenericMetalPipelines {
    lib: MetalLibrary,
    pub(super) is_metal4: bool,
    pub(super) archive_hit: bool,
    pub(super) compile_secs: f64,
    #[cfg_attr(not(test), expect(dead_code, reason = "verified by unit tests"))]
    pub(super) hot_swapped: Vec<String>,
    pub(super) rmsnorm_bf16: MetalPipeline,
    pub(super) post_norm_add_rmsnorm: MetalPipeline,
    pub(super) embed_nvfp4: Option<MetalPipeline>,
    pub(super) nvfp4: Option<Nvfp4LinearPipelines>,
    pub(super) gemm_bf16: Option<MetalPipeline>,
    pub(super) rope_kv_bf16: Option<MetalPipeline>,
    pub(super) rope_kv_bf16_batched: Option<MetalPipeline>,
    pub(super) weighted_qk_norm_rope_kv_bf16_batched: Option<MetalPipeline>,
    pub(super) qk_norm_rope_kv_bf16: Option<MetalPipeline>,
    pub(super) qk_norm_kv_nvfp4: Option<MetalPipeline>,
    pub(super) dflash_qk_norm_rope_kv: Option<MetalPipeline>,
    pub(super) gqa_attn_bf16: Option<MetalPipeline>,
    pub(super) gqa_attn_bf16_splitk: Option<MetalPipeline>,
    pub(super) gqa_attn_nvfp4_splitk: Option<MetalPipeline>,
    pub(super) gqa_attn_splitk_reduce: Option<MetalPipeline>,
    pub(super) qk_norm_rope_kv_bf16_batched: Option<MetalPipeline>,
    pub(super) qk_norm_kv_nvfp4_batched: Option<MetalPipeline>,
    pub(super) gqa_attn_bf16_batched: Option<MetalPipeline>,
    pub(super) gqa_attn_bf16_batched_splitk: Option<MetalPipeline>,
    pub(super) gqa_attn_nvfp4_splitk_batched: Option<MetalPipeline>,
    pub(super) swiglu_bf16: MetalPipeline,
    pub(super) relu2_bf16: MetalPipeline,
    pub(super) add_inplace_bf16: MetalPipeline,
    pub(super) argmax_f32: MetalPipeline,
    pub(super) router_gemm_bf16_f32: Option<MetalPipeline>,
    pub(super) moe_router_sigmoid_bias: Option<MetalPipeline>,
    pub(super) moe_router_group_topk: Option<MetalPipeline>,
    pub(super) moe_bf16_w1_relu2: Option<MetalPipeline>,
    pub(super) moe_nvfp4_w1_relu2: Option<MetalPipeline>,
    pub(super) moe_bf16_down_combine: Option<MetalPipeline>,
    pub(super) moe_nvfp4_w2_combine: Option<MetalPipeline>,
    pub(super) mamba2_conv1d_silu: Option<MetalPipeline>,
    pub(super) mamba2_ssd_scan: Option<MetalPipeline>,
    pub(super) mamba_rmsnorm_gated: Option<MetalPipeline>,
    pub(super) ihc_pre_mix_bf16: Option<MetalPipeline>,
    pub(super) ihc_post_inject_bf16: Option<MetalPipeline>,
    pub(super) compressed_indexer_key_pool_f32: Option<MetalPipeline>,
    pub(super) compressed_indexer_group_score_f32: Option<MetalPipeline>,
    pub(super) attn_sigmoid_gate_bf16: Option<MetalPipeline>,
    pub(super) gemm_fp8_b128_bf16: Option<MetalPipeline>,
    pub(super) gemm_int4_g128_bf16: Option<MetalPipeline>,
    pub(super) bmm_strided_bf16: Option<MetalPipeline>,
    pub(super) moe_int4_g128_gate_up_swiglu_bf16: Option<MetalPipeline>,
    pub(super) moe_int4_g128_down_combine_bf16: Option<MetalPipeline>,
    pub(super) dfly_mtp_fusion_bf16: Option<MetalPipeline>,
    pub(super) dfly_mtp_slot_add_bf16: Option<MetalPipeline>,
    pub(super) dfly_build_draft_idx_i32: Option<MetalPipeline>,
    pub(super) dfly_lc_add_argmax_conf_bf16: Option<MetalPipeline>,
    pub(super) dfly_lc_embed_norm_concat_bf16: Option<MetalPipeline>,
    pub(super) dfly_slot_scale_residual_bf16: Option<MetalPipeline>,
    pub(super) mla_sparse_kv_share_attn_sink_bf16: Option<MetalPipeline>,
    pub(super) mla_kv_rope_prep_bf16: Option<MetalPipeline>,
    pub(super) mla_swa_topk_i32: Option<MetalPipeline>,
    pub(super) indexer_tok_k_append_f32: Option<MetalPipeline>,
    pub(super) compressed_indexer_key_pool_rope_f32: Option<MetalPipeline>,
    pub(super) compressed_indexer_q_rope_f32: Option<MetalPipeline>,
    pub(super) compressed_indexer_select_topk_i32: Option<MetalPipeline>,
    pub(super) compressed_indexer_expand_groups_i32: Option<MetalPipeline>,
    pub(super) engram_gated_residual_bf16: Option<MetalPipeline>,
    pub(super) ihc_post_inject_pre_mix_bf16: Option<MetalPipeline>,
    pub(super) moe_csr_group_u32: Option<MetalPipeline>,
    pub(super) moe_int4_g128_gate_up_swiglu_csr_bf16: Option<MetalPipeline>,
    pub(super) moe_int4_g128_down_csr_bf16: Option<MetalPipeline>,
    pub(super) moe_weighted_combine_bf16: Option<MetalPipeline>,
    pub(super) dense_bf16: Option<DenseBf16MetalPipelines>,
    pub(super) dense_moe: Option<DenseMoeMetalPipelines>,
    pub(super) dflash: Option<DflashMetalPipelines>,
}

impl GenericMetalPipelines {
    pub(super) fn compile(dev: &MetalDevice, bundle_spec: &CanonicalBundleSpec) -> Result<Self> {
        let jit_dir = std::env::var_os(ENV_METAL_JIT_DIR)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::compile_with_jit_dir(dev, bundle_spec, jit_dir.as_deref())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "compiles all selected canonical Metal pipelines with PSO hints and optional SIPHON_METAL_JIT_DIR overrides in parallel"
    )]
    pub(super) fn compile_with_jit_dir(
        dev: &MetalDevice,
        bundle_spec: &CanonicalBundleSpec,
        jit_dir: Option<&Path>,
    ) -> Result<Self> {
        let t_compile = Instant::now();
        let jit_overrides = jit_dir.map(MetalJitOverrides::load_from_dir).transpose()?;
        let src = emit_canonical_decoder_metal_source(bundle_spec)
            .context("emitting canonical decoder MSL source from laminar-core")?;
        let lib = dev.compile_source(&src)?;
        let is_metal4 = lib.is_metal4();
        let archive_hit = lib.archive_loaded();
        let selected: BTreeSet<&str> = bundle_spec.selected_kernel_names().into_iter().collect();
        let has_nvfp4 = bundle_spec
            .weight_precisions
            .contains(&CanonicalWeightPrecision::Nvfp4W4A16);

        let all_specs: [(&str, u32, u32, bool); 63] = [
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
            ("laminar_rope_kv_append_bf16", 0, (1 << 2) | (1 << 5), false),
            (
                "laminar_rope_kv_append_bf16_batched",
                0,
                (1 << 2) | (1 << 5) | (1 << 6),
                false,
            ),
            (
                "laminar_weighted_qk_norm_rope_kv_append_bf16_batched",
                0,
                (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 8),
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

        let jit_ref = jit_overrides.as_ref();
        let m4_flags = bundle_spec.metal4_fast_path_flags();
        let has_dense_moe = m4_flags.dense_moe_fast;
        let has_dense_bf16 = m4_flags.dense_bf16_fast && !has_dense_moe;
        let (compiled_base, nvfp4, dflash, dense_bf16, dense_moe) =
            std::thread::scope(|s| -> Result<_> {
                let h_nvfp4 =
                    has_nvfp4.then(|| s.spawn(|| Nvfp4LinearPipelines::compile(dev, &lib)));
                let h_dflash = bundle_spec
                    .include_dflash
                    .then(|| s.spawn(|| DflashMetalPipelines::compile(dev, &lib, jit_ref)));
                let h_dense_bf16 = has_dense_bf16.then(|| {
                    s.spawn(|| DenseBf16MetalPipelines::compile(dev, &lib, is_metal4, jit_ref))
                });
                let h_dense_moe = has_dense_moe.then(|| {
                    s.spawn(|| DenseMoeMetalPipelines::compile(dev, &lib, is_metal4, jit_ref))
                });
                let base_pipes = compile_metal_pso_batch(dev, &lib, &active_specs, jit_ref)?;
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
                let dense_bf16 = h_dense_bf16
                    .map(|h| {
                        h.join()
                            .map_err(|_| anyhow::anyhow!("DenseBf16 Metal PSO thread panicked"))?
                    })
                    .transpose()?;
                let dense_moe = h_dense_moe
                    .map(|h| {
                        h.join()
                            .map_err(|_| anyhow::anyhow!("DenseMoE Metal PSO thread panicked"))?
                    })
                    .transpose()?;
                Ok((base_pipes, nvfp4, dflash, dense_bf16, dense_moe))
            })?;

        let hot_swapped = jit_overrides
            .as_ref()
            .map(MetalJitOverrides::take_swapped)
            .unwrap_or_default();
        if !hot_swapped.is_empty() {
            eprintln!(
                "[generic-metal] {ENV_METAL_JIT_DIR} hot-swapped {} kernel(s): {}",
                hot_swapped.len(),
                hot_swapped.join(", ")
            );
        }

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
            hot_swapped,
            rmsnorm_bf16: next().expect("rmsnorm_bf16"),
            post_norm_add_rmsnorm: next().expect("post_norm_add_rmsnorm"),
            swiglu_bf16: next().expect("swiglu_bf16"),
            relu2_bf16: next().expect("relu2_bf16"),
            add_inplace_bf16: next().expect("add_inplace_bf16"),
            argmax_f32: next().expect("argmax_f32"),
            embed_nvfp4: next(),
            gemm_bf16: next(),
            rope_kv_bf16: next(),
            rope_kv_bf16_batched: next(),
            weighted_qk_norm_rope_kv_bf16_batched: next(),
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
            dense_bf16,
            dense_moe,
            nvfp4,
            dflash,
            lib,
        };
        pipes.lib.flush_archive();
        Ok(pipes)
    }

    pub(super) fn resolve(&self, id: KernelId) -> Option<&MetalPipeline> {
        match id {
            KernelId::RmsNormBf16 => Some(&self.rmsnorm_bf16),
            KernelId::PostNormAddRmsNormBf16 => Some(&self.post_norm_add_rmsnorm),
            KernelId::AddInplaceBf16 => Some(&self.add_inplace_bf16),
            KernelId::SwigluBf16 => Some(&self.swiglu_bf16),
            KernelId::Relu2Bf16 => Some(&self.relu2_bf16),
            KernelId::ArgmaxF32 => Some(&self.argmax_f32),
            KernelId::EmbedNvfp4Bf16 => self.embed_nvfp4.as_ref(),
            KernelId::RopeKvBf16 => self.rope_kv_bf16.as_ref(),
            KernelId::RopeKvBf16Batched => self.rope_kv_bf16_batched.as_ref(),
            KernelId::WeightedQkNormRopeKvBf16Batched => {
                self.weighted_qk_norm_rope_kv_bf16_batched.as_ref()
            }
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
