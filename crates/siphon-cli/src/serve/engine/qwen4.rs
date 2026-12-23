//! Qwen 4 MoE (`qwen4_moe`) CUDA engine adapter for `siphon serve`.

use std::time::Instant;

use siphon::{
    Checkpoint, Qwen4Config, Qwen4VisionConfig,
    memory::{DEFAULT_MARGIN, gib},
    models::qwen4::{
        Qwen4CapacityPlan, Qwen4PlanInputs, Qwen4PooledPlan, available_host_ram_bytes,
    },
};
use siphon_runtime::{
    Gpu,
    model::Sampling as ModelSampling,
    qwen4::{
        DEFAULT_QWEN4_DFLASH2_DRAFT, DEFAULT_QWEN4_DRAFT, MAX_QWEN4_BATCH_VERIFY,
        Qwen4Abliteration, Qwen4Dflash2Weights, Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode,
        Qwen4KvPools, Qwen4Lora, Qwen4Model, Qwen4VisionTower, Qwen4Weights,
    },
    vmm::{PagePool, granularity as vmm_granularity, host_granularity as vmm_host_granularity},
};

use super::{
    Engine, Options,
    batch::{LoopOptions, ThinkReserve, start_continuous_batch_with_hook},
};
use crate::serve::log::log;

pub(super) fn start(options: &Options, stop: Vec<u32>) -> anyhow::Result<Engine> {
    let queue_len = options.queue;
    let greedy = options.greedy;
    let think_reserve = options
        .think_ids
        .filter(|_| options.thinking_answer_reserve > 0)
        .map(|(think_start, think_end)| ThinkReserve {
            think_start,
            think_end,
            reserve: options.thinking_answer_reserve,
        });
    let decode_floor = options.decode_floor;
    let options = options.clone();
    start_continuous_batch_with_hook(
        "qwen4-engine",
        queue_len,
        LoopOptions {
            greedy,
            think_reserve,
            decode_floor,
        },
        stop,
        move || load(&options),
        |model, control| {
            if let Some(pools) = model.kv_pools() {
                let _ = control.kv_pool.set(pools.gpu.usage());
            }
        },
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "loads Qwen 4 weights, optional drafter/abliteration, sizes capacity & batch slots, and warms graphs"
)]
fn load(options: &Options) -> anyhow::Result<(Qwen4Model, usize, usize)> {
    let t0 = Instant::now();
    let mut jit_prewarm = siphon_runtime::jit::ModelJitPrewarm::spawn(&options.model_dir);
    let gpu = Gpu::new(options.gpu_index)?;
    let config = Qwen4Config::load(&options.model_dir)?;
    let top_k_experts = config.num_experts_per_tok;
    let (num_layers, num_experts) = (config.num_hidden_layers, config.num_experts);
    let checkpoint = Checkpoint::open(&options.model_dir)?;
    let dflash_dir = (!options.fallback)
        .then_some(options.drafter.as_deref())
        .flatten();
    // Quantize dense weights in-place layer-by-layer during load (cutting peak VRAM by
    // ~2.8 GiB for FP8 or ~4.2 GiB for NVFP4). On ModelOpt NVFP4 checkpoints the MoE experts
    // are already native NVFP4 while dense projections stay BF16; `--weights auto` keeps
    // dense projections at FP8 (~0.57 GiB delta vs NVFP4 dense) to preserve full reasoning
    // and multimodal accuracy out of the box (verified at 88.38% on 198-Q GPQA Diamond).
    // Explicit `--weights nvfp4` or text-only `--preset low-vram` still selects NVFP4 dense.
    let (use_fp8, use_nvfp4) = if options.auto_weights {
        (true, false)
    } else {
        (
            options.fp8_weights,
            options.nvfp4_weights || options.nvfp4_weights_all,
        )
    };
    let use_int8 = options.int8_weights;
    let quant_dense = use_fp8 || use_int8 || use_nvfp4;
    let want_mtp_non_dmtp = !options.fallback
        && (dflash_dir.is_none() || options.streams > 1)
        && !options.draft.eq_ignore_ascii_case("off")
        && !options.draft.eq_ignore_ascii_case("none");
    let lm_head_precision = match options.lm_head.as_deref() {
        Some("int8") => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Int8,
        Some(s) => match s.parse::<siphon::LmHeadFormat>()? {
            siphon::LmHeadFormat::Bf16 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Bf16,
            siphon::LmHeadFormat::Fp8 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Fp8,
            siphon::LmHeadFormat::Nvfp4 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Nvfp4,
        },
        None if use_nvfp4 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Nvfp4,
        None if use_int8 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Int8,
        None if use_fp8 => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Fp8,
        None => siphon_runtime::qwen4::Qwen4LmHeadPrecision::Bf16,
    };
    let dense_precision = if options.nvfp4_weights_all {
        siphon_runtime::qwen4::Qwen4DensePrecision::Nvfp4All
    } else if use_nvfp4 {
        siphon_runtime::qwen4::Qwen4DensePrecision::Nvfp4
    } else if use_int8 {
        siphon_runtime::qwen4::Qwen4DensePrecision::Int8All
    } else if use_fp8 {
        siphon_runtime::qwen4::Qwen4DensePrecision::Fp8All
    } else {
        siphon_runtime::qwen4::Qwen4DensePrecision::Bf16
    };
    let gdn_state_mode: Qwen4GdnStateMode = options.gdn_state.parse().unwrap_or_default();
    let indexer_mode: Qwen4IndexerMode = options.indexer.parse().unwrap_or_default();
    let gdn_state_elem_bytes = match gdn_state_mode {
        Qwen4GdnStateMode::F32 => 4,
        Qwen4GdnStateMode::Fp8 => 1,
        Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => 2,
    };
    let ops = if quant_dense
        || lm_head_precision != siphon_runtime::qwen4::Qwen4LmHeadPrecision::Bf16
        || want_mtp_non_dmtp
        || dflash_dir.is_some()
    {
        if let Some(prewarm) = jit_prewarm.take() {
            let _ = prewarm.finish()?;
        }
        Some(siphon_runtime::ops::qwen4::Qwen4Ops::load(gpu.context())?)
    } else {
        None
    };
    let ple_residency: siphon_runtime::qwen4::Qwen4PleResidency =
        options.ple_residency.parse().unwrap_or_default();
    let offload_mode = siphon_runtime::qwen4::Qwen4OffloadMode::parse(
        &options.offload_experts_mode,
        options.offload_cpu_slots,
        options.offload_cpu_layers,
    );
    let mut weights = Qwen4Weights::load_with_offload_mode(
        &checkpoint,
        &config,
        gpu.stream(),
        ops.as_ref(),
        dense_precision,
        lm_head_precision,
        ple_residency,
        options.offload_experts,
        offload_mode,
    )?;
    let mut dflash_weights = if let Some(dir) = dflash_dir {
        Some(Qwen4Dflash2Weights::load(dir, &config, gpu.stream())?)
    } else {
        None
    };
    let is_dmtp = dflash_weights
        .as_ref()
        .is_some_and(siphon_runtime::qwen4::Qwen4Dflash2Weights::is_dmtp);
    let want_mtp = is_dmtp || want_mtp_non_dmtp;
    let has_mtp = if want_mtp {
        let mtp_ckpt;
        let mtp_source = if let Some(mtp_dir) = options.mtp.as_deref() {
            mtp_ckpt = Checkpoint::open(mtp_dir)?;
            &mtp_ckpt
        } else {
            &checkpoint
        };
        weights.load_mtp(
            mtp_source,
            &config,
            ops.as_ref().expect("ops loaded"),
            gpu.stream(),
        )?
    } else {
        false
    };
    if quant_dense {
        let ops_ref = ops.as_ref().expect("ops loaded");
        if has_mtp {
            if use_int8 {
                weights.quantize_mtp_int8_decode(ops_ref, gpu.stream())?;
            } else {
                weights.quantize_mtp_fp8_decode(ops_ref, gpu.stream())?;
            }
        }
        if let Some(dfw) = &mut dflash_weights {
            dfw.quantize_fp8_decode(ops_ref, gpu.stream())?;
        }
    }
    gpu.stream().synchronize()?;
    // Release load-time Qwen4Ops before Qwen4Model loads its own, and return temporary
    // weight-quantization pool slabs (~970 MiB) to CUDA before measuring free VRAM and
    // allocating KV caches.
    drop(ops);
    let vision_tower = if options.vision.is_some() {
        let (vcfg, _) = Qwen4VisionConfig::load_with_tokens(&options.model_dir)?;
        let mut tower = Qwen4VisionTower::load(&gpu, &checkpoint, &vcfg)?;
        tower.warmup()?;
        Some(tower)
    } else {
        None
    };
    gpu.stream().synchronize()?;
    gpu.trim_mem_pool()?;
    let kv_mode = match options.kv.as_str() {
        "fp8" => Qwen4KvMode::Fp8,
        "bf16" => Qwen4KvMode::Bf16,
        "fp8-host" => Qwen4KvMode::Fp8Host,
        "nvfp4-host" => Qwen4KvMode::Nvfp4Host,
        "auto" => {
            if options.streams > 1
                && vmm_host_granularity(gpu.context()).is_ok()
                && available_host_ram_bytes().is_some_and(|ram| ram >= (16usize << 30))
            {
                Qwen4KvMode::Nvfp4Host
            } else {
                Qwen4KvMode::Fp8
            }
        }
        other => anyhow::bail!(
            "unsupported Qwen 4 --kv format {other:?}; expected one of: auto, fp8, fp8-host, nvfp4-host, bf16"
        ),
    };
    let mem = gpu.memory()?;
    let available_vram = if let Some(cap_bytes) = options.memory {
        let used = mem.total.saturating_sub(mem.free);
        cap_bytes.saturating_sub(used).min(mem.free)
    } else {
        mem.free
    };
    let margin = options.margin.unwrap_or(DEFAULT_MARGIN);
    let has_spec = has_mtp || dflash_weights.is_some();
    let vision_scratch_reserve = if vision_tower.is_some() {
        256usize << 20
    } else {
        0
    };
    let scratch_reserve = if has_spec {
        640usize << 20
    } else {
        256usize << 20
    } + vision_scratch_reserve;
    let default_cap_limit = if matches!(kv_mode, Qwen4KvMode::Fp8Host | Qwen4KvMode::Nvfp4Host) {
        524_288
    } else {
        131_072
    };
    let kv_host_per_layer = kv_mode.host_bytes_per_pos_per_layer(&config);
    let host_ram_budget = if kv_host_per_layer > 0 {
        available_host_ram_bytes().map(Qwen4CapacityPlan::default_host_kv_budget)
    } else {
        None
    };
    let kv_vram_per_layer =
        kv_mode.vram_bytes_per_pos_per_layer_with_indexer(&config, indexer_mode);
    // Default batched MTP draft depth: K=4 maximizes C=4 throughput when KV lives in GPU VRAM,
    // while K=3 avoids extra PCIe KV traffic when KV lives in host RAM (`fp8-host`/`nvfp4-host`).
    let default_batch_spec_k = if kv_host_per_layer > 0 { 3 } else { 4 };
    let max_batch_spec_k = std::env::var("SIPHON_BATCH_SPEC_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_batch_spec_k)
        .clamp(1, 7);
    let planned_batch_spec_k =
        if options.streams > 1 && has_mtp && options.streams <= MAX_QWEN4_BATCH_VERIFY / 2 {
            (MAX_QWEN4_BATCH_VERIFY / options.streams)
                .saturating_sub(1)
                .min(max_batch_spec_k)
        } else {
            0
        };
    let batch_spec_scratch = if planned_batch_spec_k > 0 {
        let vrows = options.streams * (planned_batch_spec_k + 1);
        // Rollback buffers + argmax (~1.6 MiB/row) + non-greedy BF16 verify/MTP logits (~0.6 MiB/row).
        let per_row = if options.greedy { 1_700_000 } else { 2_300_000 };
        vrows.saturating_mul(per_row)
    } else {
        0
    };
    let plan_inputs = Qwen4PlanInputs {
        available_vram,
        margin,
        scratch_reserve: if options.streams > 1 && has_spec {
            (960usize << 20) + vision_scratch_reserve + batch_spec_scratch
        } else if options.streams > 1 {
            (512usize << 20) + vision_scratch_reserve
        } else {
            scratch_reserve
        },
        requested_streams: options.streams,
        requested_capacity: options.capacity,
        has_mtp,
        kv_vram_bytes_per_pos_per_layer: kv_vram_per_layer,
        default_cap_limit,
        gdn_state_elem_bytes,
    };

    // For multi-stream serving (`streams > 1`), use shared CUDA VMM GPU + host page pools when
    // supported so many concurrent slots dynamically share 8M+ total KV tokens while letting any
    // individual stream grow up to `slot_capacity` (`<= 1M`).
    let vmm_caps = if options.streams > 1 {
        match vmm_granularity(gpu.context()) {
            Ok((gpu_page, _)) => {
                if kv_host_per_layer > 0 {
                    vmm_host_granularity(gpu.context())
                        .ok()
                        .map(|(host_page, _)| (gpu_page, host_page))
                } else {
                    Some((gpu_page, gpu_page))
                }
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let (streams, capacity, kv_pools, static_host_kv_bytes, pooled_plan_opt) =
        if let Some((gpu_page, host_page)) = vmm_caps {
            let pooled = Qwen4PooledPlan::estimate(
                &config,
                &plan_inputs,
                kv_host_per_layer,
                host_ram_budget,
                gpu_page,
                host_page,
            );
            let gpu_pool = PagePool::new_device_lazy(gpu.context(), pooled.gpu_pool_pages)?;
            let host_pool = if kv_host_per_layer > 0 && pooled.host_pool_pages > 0 {
                Some(PagePool::new_host_lazy(
                    gpu.context(),
                    pooled.host_pool_pages,
                )?)
            } else {
                None
            };
            (
                pooled.streams,
                pooled.slot_capacity,
                Some(Qwen4KvPools {
                    gpu: gpu_pool,
                    host: host_pool,
                }),
                0usize,
                Some(pooled),
            )
        } else {
            let plan = Qwen4CapacityPlan::estimate_with_host_budget(
                &config,
                &plan_inputs,
                kv_host_per_layer,
                host_ram_budget,
            );
            (
                plan.streams,
                plan.capacity,
                None,
                plan.total_host_kv_bytes,
                None,
            )
        };

    let abliteration = if let Some(path) = &options.abliterate {
        Some(Qwen4Abliteration::load(
            gpu.stream(),
            path,
            &config,
            options.abliterate_scale,
        )?)
    } else {
        None
    };
    let lora = if let Some(spec) = &options.lora {
        let combined = spec.clone().with_scale_multiplier(options.lora_scale)?;
        Some(Qwen4Lora::load(
            gpu.stream(),
            &combined.path,
            &config,
            combined.scale,
        )?)
    } else {
        None
    };
    if let Some(prewarm) = jit_prewarm.take() {
        let _ = prewarm.finish()?;
    }
    let mut model = Qwen4Model::new_with_pools_and_indexer(
        &gpu,
        config,
        weights,
        capacity,
        kv_mode,
        gdn_state_mode,
        indexer_mode,
        kv_pools,
    )?;
    let batch_spec_k = if streams > 1 && model.has_mtp() && streams <= MAX_QWEN4_BATCH_VERIFY / 2 {
        (MAX_QWEN4_BATCH_VERIFY / streams)
            .saturating_sub(1)
            .min(max_batch_spec_k)
    } else {
        0
    };
    if streams > 1 {
        if batch_spec_k > 0 {
            model.reserve_batch_spec(streams, batch_spec_k)?;
            if !options.greedy {
                model.preallocate_batch_spec_logits()?;
            }
        } else {
            model.reserve_batch(streams)?;
        }
    }
    if let Some(tower) = vision_tower {
        model.attach_vision(tower);
    }
    if let Some(dfw) = dflash_weights {
        let causal = dfw.is_causal;
        model.attach_dflash2(&gpu, dfw, causal)?;
    }
    if let Some(edit) = abliteration {
        let active = edit.active_layers;
        let sc = edit.scale;
        model.attach_abliteration(Some(edit))?;
        log!("attached Qwen4 abliteration edit ({active} layers, scale={sc:.3})");
    }
    if let Some(adapter) = lora {
        let active_l = adapter.active_layers;
        let active_m = adapter.active_modules;
        let max_r = adapter.max_rank;
        let sc = adapter.scale;
        model.attach_lora(Some(adapter))?;
        log!(
            "attached Qwen4 LoRA adapter ({active_l} layers, {active_m} modules, r<={max_r}, scale={sc:.3})"
        );
    }
    // Warm up dense decode (and DFlash 2 or MTP draft + verify) CUDA graphs once before serving.
    let tok = model.prefill(&[1])?;
    let _ = model.step(tok)?;
    if model.has_dflash2() {
        model.reset()?;
        let tok = model.prefill(&[1, 2])?;
        let _ = model.spec_step_dflash2(tok, DEFAULT_QWEN4_DFLASH2_DRAFT, ModelSampling::GREEDY)?;
        model.warmup_dflash2_graphs(DEFAULT_QWEN4_DFLASH2_DRAFT, ModelSampling::GREEDY)?;
    } else if model.has_mtp() {
        model.reset()?;
        let tok = model.prefill(&[1, 2])?;
        let _ = model.spec_step(tok, DEFAULT_QWEN4_DRAFT, ModelSampling::GREEDY)?;
        model.warmup_mtp_graphs(DEFAULT_QWEN4_DRAFT, ModelSampling::GREEDY)?;
    }
    model.reset()?;
    let prefix_cache_bytes = if options.prefix_entries > 0 {
        let budget = if options.host_cache > 0 {
            options.host_cache
        } else {
            available_host_ram_bytes().map_or(2usize << 30, |ram| {
                (ram / 8).clamp(512usize << 20, 8usize << 30)
            })
        };
        model.enable_prefix_cache(options.prefix_entries, budget, options.prefix_ttl);
        budget
    } else {
        0
    };
    // Unmap warmup pages and lock down the exact remaining VRAM into the GPU VMM page pool
    // (while keeping the host VMM pool lazy so idle servers pin 0 GiB of host KV RAM).
    if let Some(pools) = model.kv_pools().cloned() {
        model.release_all_slots()?;
        gpu.trim_mem_pool()?;
        let post_warm = gpu.memory()?;
        let page = pools.gpu.page_bytes();
        let avail_extra_pages = post_warm.free.saturating_sub(margin) / page;
        let safe_gpu_pages = pools
            .gpu
            .created_pages()
            .saturating_add(avail_extra_pages)
            .min(pools.gpu.total_pages());
        pools.gpu.set_max_pages(safe_gpu_pages);
        pools.gpu.preallocate_all()?;
    }
    let after = gpu.memory()?;
    let draft_tag = if model.has_dflash2() && batch_spec_k > 0 {
        format!(" + DFlash2 + MTP(batch K={batch_spec_k})")
    } else if model.has_dflash2() {
        " + DFlash2".to_owned()
    } else if model.has_mtp() && batch_spec_k > 0 {
        format!(" + MTP(batch K={batch_spec_k})")
    } else if model.has_mtp() {
        " + MTP".to_owned()
    } else {
        String::new()
    };
    let prefix_tag = if prefix_cache_bytes > 0 {
        format!(
            ", prefix_cache={} ({} GiB RAM)",
            options.prefix_entries,
            gib(prefix_cache_bytes)
        )
    } else {
        String::new()
    };
    let ablit_tag = if model.has_abliteration() {
        " + abliterate"
    } else {
        ""
    };
    let lora_tag = if model.has_lora() { " + lora" } else { "" };
    let vision_tag = if model.has_vision() { " + vision" } else { "" };
    let kv_pool_tag = if let (Some(pools), Some(pp)) = (model.kv_pools(), pooled_plan_opt) {
        let gpu_bytes = pools.gpu.total_pages() * pools.gpu.page_bytes();
        if let Some(hp) = &pools.host {
            let host_bytes = hp.total_pages() * hp.page_bytes();
            format!(
                "pooled {} tokens across {streams} streams (max {capacity}/stream, {} GiB GPU pool, up to {} GiB lazy host pool)",
                pp.pooled_tokens,
                gib(gpu_bytes),
                gib(host_bytes),
            )
        } else {
            format!(
                "pooled {} tokens across {streams} streams (max {capacity}/stream, {} GiB GPU pool)",
                pp.pooled_tokens,
                gib(gpu_bytes),
            )
        }
    } else if static_host_kv_bytes > 0 {
        format!(
            "capacity {capacity} tokens, {} GiB pinned host KV",
            gib(static_host_kv_bytes)
        )
    } else {
        format!("capacity {capacity} tokens")
    };
    let ple_tag = if model.has_mmap_ple() {
        ", ple=mmap"
    } else {
        ", ple=pinned"
    };
    let offload_tag = if options.offload_experts > 0 {
        let mode_label = offload_mode.label();
        if let Some((threads, slots)) = model.cpu_offload_info() {
            let gpu_slots = top_k_experts.saturating_sub(slots);
            let cpu_layers = model.cpu_offload_layers();
            if gpu_slots > 0 {
                format!(
                    ", offload={}L({mode_label}:{threads}t/{slots}cpu+{gpu_slots}uva,{cpu_layers}L)",
                    options.offload_experts
                )
            } else {
                format!(
                    ", offload={}L({mode_label}:{threads}t/{slots}exp,{cpu_layers}L)",
                    options.offload_experts
                )
            }
        } else {
            format!(", offload={}L({mode_label})", options.offload_experts)
        }
    } else {
        String::new()
    };
    log!(
        "loaded Qwen4 ({num_layers}L, {num_experts}E) [{}]{draft_tag}{vision_tag}{ablit_tag}{lora_tag} (kv={}, streams={streams}{ple_tag}{offload_tag}{prefix_tag}) in {:.1} s: {kv_pool_tag}, {}/{} GiB VRAM free",
        model.format_label(),
        model.kv_mode().label(),
        t0.elapsed().as_secs_f64(),
        gib(after.free),
        gib(after.total),
    );
    Ok((model, capacity, streams))
}
