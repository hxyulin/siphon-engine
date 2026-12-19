//! NVIDIA CUDA benchmark runners (`Inkling 2`, `Qwen 4`, `Mistral 5`, and `Muse Glimmer 1.5`).

use std::{fs, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{
    Checkpoint, Dflash2StepResult, Mistral5Config, MuseGlimmerConfig, MuseGlimmerKvMode,
    Qwen4Config, SamplingParams, TekkenTokenizer,
    models::qwen4::{
        Qwen4CapacityPlan, Qwen4PlanInputs, Qwen4PooledPlan, available_host_ram_bytes,
    },
};
use siphon_runtime::{
    Gpu,
    mistral5::{
        DEFAULT_PREFILL_CHUNK as M5_DEFAULT_PREFILL_CHUNK, Mistral5CudaModel,
        Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MoePrecision,
    },
    muse_glimmer::MuseGlimmerCudaModel,
    ops::{qwen4::Qwen4Ops, sample::Sampling},
    qwen4::{
        DEFAULT_QWEN4_DFLASH2_DRAFT, DEFAULT_QWEN4_DRAFT, EvalOptions, MAX_QWEN4_BATCH_VERIFY,
        MAX_QWEN4_VERIFY, Qwen4Abliteration, Qwen4DensePrecision, Qwen4Dflash2Weights,
        Qwen4GdnStateMode, Qwen4IndexerMode, Qwen4KvMode, Qwen4KvPools, Qwen4LmHeadPrecision,
        Qwen4Model, Qwen4OffloadMode, Qwen4PleResidency, Qwen4Weights,
    },
    vmm::{PagePool, granularity as vmm_granularity, host_granularity as vmm_host_granularity},
};

use super::{
    Args,
    common::{
        Mistral5BenchModel, MtpBenchStep, MuseGlimmerBenchModel, load_muse_glimmer_prompt,
        parse_tokens_file, run_mistral5_eval_ppl, run_mistral5_one, run_muse_glimmer_bench,
    },
};

impl Mistral5BenchModel for Mistral5CudaModel {
    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }

    fn has_mtp(&self) -> bool {
        Self::has_mtp(self)
    }

    fn prefill_logits(&mut self, prompt: &[u32]) -> Result<&[f32]> {
        self.prefill(prompt)
    }

    fn step_logits(&mut self, token: u32) -> Result<&[f32]> {
        self.step(token)
    }

    fn prefill_mtp_tok(
        &mut self,
        prompt: &[u32],
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<u32> {
        self.prefill_mtp(prompt, temp, top_p, min_p, rng)
    }

    fn step_mtp_bench(
        &mut self,
        token: u32,
        k: usize,
        temp: f32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> Result<MtpBenchStep> {
        let r = self.step_mtp(token, k, temp, top_p, min_p, rng)?;
        Ok(MtpBenchStep {
            tokens: r.tokens,
            drafted: r.drafted,
            accepted: r.accepted,
        })
    }
}

impl MuseGlimmerBenchModel for MuseGlimmerCudaModel {
    fn config(&self) -> &MuseGlimmerConfig {
        Self::config(self)
    }

    fn device_name(&self) -> String {
        Self::device_name(self)
    }

    fn kv_mode(&self) -> MuseGlimmerKvMode {
        Self::kv_mode(self)
    }

    fn total_weight_bytes(&self) -> usize {
        Self::total_weight_bytes(self)
    }

    fn has_dflash(&self) -> bool {
        Self::has_dflash(self)
    }

    fn reset_slot0(&mut self) {
        self.reset();
    }

    fn prefill_last(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.prefill(tokens)
    }

    fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Self::prefill_all_logits(self, tokens)
    }

    fn step_last(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step(token)
    }

    fn step_greedy(&mut self, token: u32) -> Result<u32> {
        Self::step_greedy(self, token)
    }

    fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        Self::step_dflash2(self, anchor_tok, sampling, rng)
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "standalone CUDA Mistral 5 benchmark & MTP parity entrypoint"
)]
fn run_mistral5_cuda(args: &Args) -> anyhow::Result<()> {
    let cfg = Mistral5Config::load(&args.model_dir)?;
    let tok = TekkenTokenizer::load(&args.model_dir)?;
    let precision = match args.weights.as_deref() {
        Some("bf16") => Mistral5DensePrecision::Bf16,
        Some("int8") => Mistral5DensePrecision::Int8,
        _ => Mistral5DensePrecision::Mxfp8,
    };
    let quant_manifest =
        siphon_runtime::absvq::SiphonQuantManifest::load_optional(&args.model_dir)?;
    let kv_precision = if args.kv == "nvfp4-host" {
        Mistral5KvPrecision::Nvfp4Host
    } else if args.kv == "nvfp4" {
        Mistral5KvPrecision::Nvfp4
    } else {
        quant_manifest
            .as_ref()
            .map_or(Mistral5KvPrecision::Bf16, |m| m.default_kv_precision)
    };
    let moe_precision = Mistral5MoePrecision::from_cli_str(&args.experts);

    let is_eval_ppl =
        args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some();
    let prompt_ids: Vec<u32> = if let Some(path) = &args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(raw) = &args.tokens {
        raw.split(',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                p.parse::<u32>()
                    .with_context(|| format!("parsing token {p:?}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    } else {
        let prompt_text = args
            .prompt
            .as_deref()
            .unwrap_or("What is 2 + 2? Answer concisely.");
        if is_eval_ppl && args.reasoning_effort == "none" && args.system.is_none() {
            let mut ids = vec![1u32];
            ids.extend(tok.encode_text(prompt_text));
            ids
        } else {
            let effort = (!args.reasoning_effort.eq_ignore_ascii_case("none")
                && !args.reasoning_effort.eq_ignore_ascii_case("off"))
            .then_some(args.reasoning_effort.as_str());
            tok.encode_chat(args.system.as_deref(), prompt_text, effort)
        }
    };

    let capacity = args
        .capacity
        .unwrap_or(8192)
        .max(prompt_ids.len() + args.steps + 16)
        .max(1024);
    let max_chunk = if capacity >= 131_072 {
        64
    } else {
        M5_DEFAULT_PREFILL_CHUNK.min(capacity)
    };
    let mut model = Mistral5CudaModel::load_with_options(
        0,
        &args.model_dir,
        capacity,
        max_chunk,
        precision,
        kv_precision,
        moe_precision,
    )?;
    let mtp_draft_steps = if model.has_mtp() && !args.no_mtp {
        args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
    } else {
        0
    };
    println!(
        "Mistral 5 CUDA: {} | {} | dense={:?} | kv={:?} | moe={:?} | mtp_k={} | weights={:.2} GiB | prompt={} tok | steps={}",
        cfg.summary_line(),
        model.device_name(),
        model.dense_precision(),
        model.kv_precision(),
        model.moe_precision(),
        mtp_draft_steps,
        model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        prompt_ids.len(),
        args.steps,
    );

    if is_eval_ppl {
        return run_mistral5_eval_ppl(
            &mut model,
            &prompt_ids,
            args.save_ref_logprobs.as_deref(),
            args.compare_ref_logprobs.as_deref(),
        );
    }

    let stats = run_mistral5_one(
        &mut model,
        &prompt_ids,
        args.steps,
        args.temp,
        args.top_p,
        args.min_p,
        args.seed,
        mtp_draft_steps,
    )?;
    let gen_ids = stats.tokens;
    let decode_steps = gen_ids.len().saturating_sub(1);
    let prefill_tok_s = if stats.prefill_ms > 0.0 {
        prompt_ids.len() as f64 / (stats.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if stats.decode_ms > 0.0 && decode_steps > 0 {
        decode_steps as f64 / (stats.decode_ms / 1000.0)
    } else {
        0.0
    };
    let text = tok.decode(&gen_ids, true);

    println!(
        "Prefill: {} tokens in {:.2} ms ({prefill_tok_s:.1} tok/s)",
        prompt_ids.len(),
        stats.prefill_ms
    );
    println!(
        "Decode:  {decode_steps} tokens in {:.2} ms ({decode_tok_s:.2} tok/s, stop={})",
        stats.decode_ms, stats.stop_reason
    );
    if stats.mtp_rounds > 0 {
        let avg_tok = decode_steps as f64 / stats.mtp_rounds as f64;
        let acc_pct = if stats.mtp_drafted > 0 {
            100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
        } else {
            0.0
        };
        println!(
            "MTP:     rounds={} drafted={} accepted={} ({acc_pct:.1}%) avg_tok/round={avg_tok:.2}",
            stats.mtp_rounds, stats.mtp_drafted, stats.mtp_accepted
        );
    }
    if args.check_parity && mtp_draft_steps > 0 && args.temp <= 0.0 {
        let plain = run_mistral5_one(
            &mut model,
            &prompt_ids,
            args.steps,
            0.0,
            args.top_p,
            args.min_p,
            args.seed,
            0,
        )?;
        let plain_dec = plain.tokens.len().saturating_sub(1);
        let plain_tok_s = if plain.decode_ms > 0.0 && plain_dec > 0 {
            plain_dec as f64 / (plain.decode_ms / 1000.0)
        } else {
            0.0
        };
        let speedup = if plain_tok_s > 0.0 {
            decode_tok_s / plain_tok_s
        } else {
            0.0
        };
        if gen_ids == plain.tokens {
            println!(
                "Parity:  EXACT 100% BIT-IDENTICAL ({} tokens)! Plain={plain_tok_s:.2} tok/s vs MTP={decode_tok_s:.2} tok/s ({speedup:.2}x)",
                gen_ids.len()
            );
        } else {
            bail!(
                "MTP parity mismatch! mtp={:?} vs plain={:?}",
                &gen_ids[..gen_ids.len().min(32)],
                &plain.tokens[..plain.tokens.len().min(32)]
            );
        }
    }
    println!("--- Output ---\n{text}\n--------------");
    if let Some(path) = &args.json_out {
        let summary = serde_json::json!({
            "model": cfg.summary_line(),
            "device": model.device_name(),
            "prompt_tokens": prompt_ids.len(),
            "generated_tokens": gen_ids.len(),
            "prefill_ms": stats.prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_ms": stats.decode_ms,
            "decode_tok_s": decode_tok_s,
            "stop_reason": stats.stop_reason,
            "generated_ids": gen_ids,
            "text": text,
        });
        fs::write(path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "CLI benchmark, parity, and teacher-forcing evaluation loop in one entrypoint"
)]
pub(super) fn run(args: Args) -> anyhow::Result<()> {
    if siphon::detect_model_arch(&args.model_dir).ok() == Some(siphon::ModelArch::MuseGlimmer) {
        return run_muse_glimmer_cuda(&args);
    }
    if Mistral5Config::is_mistral5_dir(&args.model_dir) {
        return run_mistral5_cuda(&args);
    }
    // Default prompt: "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>"
    let mut jit_prewarm = siphon_runtime::jit::ModelJitPrewarm::spawn(&args.model_dir);
    let prompt: Vec<u32> = if let Some(path) = &args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(raw) = &args.tokens {
        raw.split(',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                p.parse::<u32>()
                    .with_context(|| format!("parsing token {p:?}"))
            })
            .collect::<Result<_, _>>()?
    } else {
        vec![
            248_045, 846, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 248_046, 198, 248_045, 74_455,
            198, 248_068,
        ]
    };
    ensure!(!prompt.is_empty(), "prompt cannot be empty");

    let steps = args.steps;
    let capacity = args.capacity.unwrap_or_else(|| 4096.max(prompt.len()));
    let kv_mode: Qwen4KvMode = args.kv.parse()?;
    let ple_residency: Qwen4PleResidency = args.ple.parse()?;
    let offload_mode = if args.cpu_offload_experts {
        Qwen4OffloadMode::CpuAvx512
    } else {
        Qwen4OffloadMode::parse(
            &args.offload_experts_mode,
            args.offload_cpu_slots,
            args.offload_cpu_layers,
        )
    };
    let gdn_state_mode: Qwen4GdnStateMode = args.gdn_state.parse()?;
    let indexer_mode: Qwen4IndexerMode = args.indexer.parse()?;
    let fp8_dense =
        args.fp8_dense || args.keep_sensitive_bf16 || args.weights.as_deref() == Some("fp8");
    let int8_dense = args.weights.as_deref() == Some("int8");
    let nvfp4_dense_all = args.nvfp4_dense_all || args.weights.as_deref() == Some("nvfp4-all");
    let nvfp4_dense =
        args.nvfp4_dense || nvfp4_dense_all || args.weights.as_deref() == Some("nvfp4");
    let keep_sensitive_bf16 = args.keep_sensitive_bf16;

    let mut dflash_dir = args.dflash;
    let dflash_steps = args.dflash_steps.unwrap_or(DEFAULT_QWEN4_DFLASH2_DRAFT);
    let dflash_causal = if args.dflash_causal {
        Some(true)
    } else if args.dflash_bidir {
        Some(false)
    } else {
        None
    };
    let mtp_steps = args.mtp_steps.unwrap_or(DEFAULT_QWEN4_DRAFT);
    let mtp_adaptive = !args.mtp_fixed;
    let eval_ppl =
        args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some();
    let mut use_mtp = !args.no_mtp
        && (args.mtp || args.mtp_steps.is_some() || args.mtp_adaptive || args.mtp_fixed);
    if args.check_parity && dflash_dir.is_none() {
        use_mtp = true;
    }
    if dflash_dir.is_some() {
        use_mtp = false;
    }
    if eval_ppl {
        use_mtp = false;
        dflash_dir = None;
    }

    let gpu = Gpu::new(0)?;
    let config = Qwen4Config::load(&args.model_dir)?;
    let top_k_experts = config.num_experts_per_tok;
    let t0 = Instant::now();
    let checkpoint = Checkpoint::open(&args.model_dir)?;
    let quant_dense = fp8_dense || int8_dense || nvfp4_dense;
    let lm_head_precision = match args.lm_head.as_deref() {
        Some("nvfp4") => Qwen4LmHeadPrecision::Nvfp4,
        Some("int8") => Qwen4LmHeadPrecision::Int8,
        Some("fp8") => Qwen4LmHeadPrecision::Fp8,
        Some("bf16") => Qwen4LmHeadPrecision::Bf16,
        _ if int8_dense => Qwen4LmHeadPrecision::Int8,
        _ if quant_dense => Qwen4LmHeadPrecision::Fp8,
        _ => Qwen4LmHeadPrecision::Bf16,
    };
    let need_ops_for_load = quant_dense
        || lm_head_precision != Qwen4LmHeadPrecision::Bf16
        || use_mtp
        || dflash_dir.is_some();
    let ops = if need_ops_for_load {
        if let Some(prewarm) = jit_prewarm.take() {
            let _ = prewarm.finish()?;
        }
        Some(Qwen4Ops::load(gpu.context())?)
    } else {
        None
    };
    let dense_precision = if nvfp4_dense_all {
        Qwen4DensePrecision::Nvfp4All
    } else if nvfp4_dense {
        Qwen4DensePrecision::Nvfp4
    } else if int8_dense {
        Qwen4DensePrecision::Int8All
    } else if !fp8_dense {
        Qwen4DensePrecision::Bf16
    } else if keep_sensitive_bf16 {
        Qwen4DensePrecision::Fp8KeepSensitive
    } else {
        Qwen4DensePrecision::Fp8All
    };
    let dense_tag = match dense_precision {
        Qwen4DensePrecision::Bf16 => "",
        Qwen4DensePrecision::Fp8All => "+fp8-dense",
        Qwen4DensePrecision::Fp8KeepSensitive => "+fp8-dense-safe",
        Qwen4DensePrecision::Int8All => "+int8-dense",
        Qwen4DensePrecision::Nvfp4 => "+nvfp4-dense",
        Qwen4DensePrecision::Nvfp4All => "+nvfp4-dense-all",
    };
    let mut weights = Qwen4Weights::load_with_offload_mode(
        &checkpoint,
        &config,
        gpu.stream(),
        ops.as_ref(),
        dense_precision,
        lm_head_precision,
        ple_residency,
        args.offload_experts,
        offload_mode,
    )?;
    let mut dflash_weights = if let Some(dir) = &dflash_dir {
        Some(Qwen4Dflash2Weights::load(dir, &config, gpu.stream())?)
    } else {
        None
    };
    let is_dmtp = dflash_weights
        .as_ref()
        .is_some_and(Qwen4Dflash2Weights::is_dmtp);
    let load_mtp = use_mtp || is_dmtp;
    if load_mtp {
        let loaded = weights.load_mtp(
            &checkpoint,
            &config,
            ops.as_ref().expect("ops loaded"),
            gpu.stream(),
        )?;
        ensure!(loaded, "checkpoint does not contain bundled MTP weights");
    }
    if quant_dense {
        let ops_ref = ops.as_ref().expect("ops loaded");
        if load_mtp {
            if int8_dense {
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
    if let Some(prewarm) = jit_prewarm.take() {
        let _ = prewarm.finish()?;
    }
    // Release load-time Qwen4Ops before Qwen4Model loads its own, and return temporary
    // weight-quantization pool slabs (~970 MiB) to CUDA before allocating KV caches.
    drop(ops);
    gpu.trim_mem_pool()?;
    let load_s = t0.elapsed().as_secs_f64();
    let format_label = weights.format_label();
    let resolved_dflash_causal =
        dflash_causal.unwrap_or_else(|| dflash_weights.as_ref().is_some_and(|dfw| dfw.is_causal));
    let draft_tag = if is_dmtp {
        if resolved_dflash_causal {
            "+DMTP(causal)"
        } else {
            "+DMTP"
        }
    } else if dflash_weights.is_some() {
        if resolved_dflash_causal {
            "+DFlash2(causal)"
        } else {
            "+DFlash2"
        }
    } else if use_mtp {
        "+MTP"
    } else {
        ""
    };
    let lm_head_label = if weights.has_nvfp4_lm_head() {
        "nvfp4"
    } else if weights.lm_head.is_int8() {
        "int8"
    } else if weights.lm_head.is_fp8() {
        "fp8"
    } else {
        "bf16"
    };
    let lm_head_tag = if weights.has_nvfp4_lm_head() {
        "+lm-head-nvfp4"
    } else if weights.lm_head.is_int8() {
        "+lm-head-int8"
    } else {
        ""
    };
    let ple_label = weights
        .layers
        .iter()
        .find_map(|lw| lw.ple.as_ref().map(|p| p.ngram_table.label()))
        .unwrap_or("none");
    let offload_tag = match weights.offloaded_expert_layers() {
        0 => String::new(),
        n => format!("+offload-{n}L({})", offload_mode.label()),
    };
    let mem = gpu.memory()?;
    eprintln!(
        "loaded Qwen4-35B-A3B [{format_label}{dense_tag}{lm_head_tag}{draft_tag}{offload_tag}, ple={ple_label}] in {load_s:.2}s | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
        mem.free as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let abliteration = if let Some(path) = &args.abliterate {
        Some(Qwen4Abliteration::load(
            gpu.stream(),
            path,
            &config,
            args.abliterate_scale,
        )?)
    } else {
        None
    };
    let kv_pools = if args.pooled {
        let kv_host_per_layer = kv_mode.host_bytes_per_pos_per_layer(&config);
        let kv_vram_per_layer =
            kv_mode.vram_bytes_per_pos_per_layer_with_indexer(&config, indexer_mode);
        let (gpu_page, _) = vmm_granularity(gpu.context())?;
        let host_page = if kv_host_per_layer > 0 {
            vmm_host_granularity(gpu.context())?.0
        } else {
            gpu_page
        };
        let host_budget = if kv_host_per_layer > 0 {
            available_host_ram_bytes().map(Qwen4CapacityPlan::default_host_kv_budget)
        } else {
            None
        };
        let gdn_elem_bytes = match gdn_state_mode {
            Qwen4GdnStateMode::F32 => 4,
            Qwen4GdnStateMode::Fp8 => 1,
            Qwen4GdnStateMode::Fp16 | Qwen4GdnStateMode::Bf16 => 2,
        };
        let plan = Qwen4PooledPlan::estimate(
            &config,
            &Qwen4PlanInputs {
                available_vram: mem.free,
                margin: 256usize << 20,
                scratch_reserve: if use_mtp || dflash_weights.is_some() {
                    960usize << 20
                } else {
                    512usize << 20
                },
                requested_streams: args.batch.max(1),
                requested_capacity: Some(capacity),
                has_mtp: use_mtp,
                kv_vram_bytes_per_pos_per_layer: kv_vram_per_layer,
                default_cap_limit: capacity,
                gdn_state_elem_bytes: gdn_elem_bytes,
            },
            kv_host_per_layer,
            host_budget,
            gpu_page,
            host_page,
        );
        let gpu_pool = PagePool::new_device_lazy(gpu.context(), plan.gpu_pool_pages)?;
        let host_pool = if kv_host_per_layer > 0 && plan.host_pool_pages > 0 {
            Some(PagePool::new_host_lazy(
                gpu.context(),
                plan.host_pool_pages,
            )?)
        } else {
            None
        };
        eprintln!(
            "VMM KV pools: {} pooled tokens across {} streams (max {}/stream | GPU pool {:.2} GiB [{} pages], host pool {:.2} GiB lazy [{} pages])",
            plan.pooled_tokens,
            plan.streams,
            plan.slot_capacity,
            plan.gpu_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.gpu_pool_pages,
            plan.host_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.host_pool_pages,
        );
        Some(Qwen4KvPools {
            gpu: gpu_pool,
            host: host_pool,
        })
    } else {
        None
    };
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
    if use_mtp {
        model.set_mtp_adaptive(mtp_adaptive);
    }
    if let Some(dfw) = dflash_weights {
        model.attach_dflash2(&gpu, dfw, resolved_dflash_causal)?;
    }
    if let Some(edit) = abliteration {
        let active = edit.active_layers;
        let kb = edit.device_bytes() as f64 / 1024.0;
        let sc = edit.scale;
        model.attach_abliteration(Some(edit))?;
        eprintln!("attached abliteration edit: {active} layers, scale={sc:.3} ({kb:.1} KiB)");
    }
    let mem2 = gpu.memory()?;
    let cpu_layers = model.cpu_offload_layers();
    let cpu_tag = match (model.cpu_offload_info(), model.cpu_offload_isa()) {
        (Some((threads, slots)), Some(isa)) => {
            let gpu_slots = top_k_experts.saturating_sub(slots);
            if gpu_slots > 0 {
                format!(", dual-bus={threads}t/{slots}cpu+{gpu_slots}uva({isa}, {cpu_layers}L)")
            } else {
                format!(", cpu-moe={threads}t/{slots}exp({isa}, {cpu_layers}L)")
            }
        }
        (Some((threads, slots)), None) => {
            format!(", cpu-moe={threads}t/{slots}exp({cpu_layers}L)")
        }
        (None, _) => String::new(),
    };
    eprintln!(
        "allocated model state (cap={capacity}, kv={}, gdn={}, idx={}{cpu_tag}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
        kv_mode.label(),
        gdn_state_mode.label(),
        indexer_mode.label(),
        mem2.free as f64 / (1024.0 * 1024.0 * 1024.0),
        mem2.total as f64 / (1024.0 * 1024.0 * 1024.0),
        mem2.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    if eval_ppl {
        let eval_opts = EvalOptions {
            save_ref_logprobs: args.save_ref_logprobs.as_deref(),
            compare_ref_logprobs: args.compare_ref_logprobs.as_deref(),
        };
        let t_eval = Instant::now();
        let res = model.eval_sequence(&prompt, &eval_opts)?;
        let eval_ms = t_eval.elapsed().as_secs_f64() * 1e3;
        let tok_per_s = (res.num_positions as f64) / (eval_ms * 1e-3);

        eprintln!(
            "eval [{format_label}{dense_tag} gdn={}]: {} positions in {eval_ms:.2} ms ({tok_per_s:.1} tok/s) | \
             NLL={:.6} PPL={:.6} H={:.6} top1_acc={:.2}%",
            gdn_state_mode.label(),
            res.num_positions,
            res.mean_nll,
            res.ppl,
            res.mean_entropy,
            res.top1_acc * 100.0,
        );
        if let Some(cmp) = &res.comparison {
            eprintln!(
                "  vs ref: PPL_ref={:.6} PPL_test={:.6} delta_PPL={:+.6} delta_NLL={:+.6} | \
                 KL(ref||test)={:.6} KL(test||ref)={:.6} JSD={:.6} | \
                 top1_agree={:.2}% top5_hit={:.2}% | |dNLL| mean={:.5} p95={:.5} max={:.5}",
                cmp.ref_ppl,
                res.ppl,
                cmp.delta_ppl,
                cmp.delta_nll,
                cmp.kl_fwd,
                cmp.kl_rev,
                cmp.jsd,
                cmp.top1_agree * 100.0,
                cmp.top5_hit * 100.0,
                cmp.mean_abs_nll_diff,
                cmp.p95_abs_nll_diff,
                cmp.max_abs_nll_diff,
            );
        }

        let comparison_json = res.comparison.as_ref().map(|cmp| {
            serde_json::json!({
                "ref_mean_nll": cmp.ref_mean_nll,
                "ref_ppl": cmp.ref_ppl,
                "delta_ppl": cmp.delta_ppl,
                "delta_nll": cmp.delta_nll,
                "ref_mean_entropy": cmp.ref_mean_entropy,
                "kl_fwd": cmp.kl_fwd,
                "kl_rev": cmp.kl_rev,
                "jsd": cmp.jsd,
                "top1_agree": cmp.top1_agree,
                "top5_hit": cmp.top5_hit,
                "mean_abs_nll_diff": cmp.mean_abs_nll_diff,
                "p95_abs_nll_diff": cmp.p95_abs_nll_diff,
                "max_abs_nll_diff": cmp.max_abs_nll_diff,
            })
        });
        let report = serde_json::json!({
            "model_dir": args.model_dir.display().to_string(),
            "format": format_label,
            "fp8_dense": fp8_dense,
            "nvfp4_dense": nvfp4_dense,
            "nvfp4_dense_all": nvfp4_dense_all,
            "gdn_state": gdn_state_mode.label(),
            "indexer": indexer_mode.label(),
            "lm_head": lm_head_label,
            "tokens": prompt.len(),
            "num_positions": res.num_positions,
            "mean_nll": res.mean_nll,
            "ppl": res.ppl,
            "mean_entropy": res.mean_entropy,
            "top1_acc": res.top1_acc,
            "eval_ms": eval_ms,
            "tok_per_s": tok_per_s,
            "comparison": comparison_json,
        });
        let pretty = serde_json::to_string_pretty(&report)?;
        println!("{pretty}");
        if let Some(path) = args.json_out {
            fs::write(&path, format!("{pretty}\n"))
                .with_context(|| format!("writing JSON report to {}", path.display()))?;
        }
        return Ok(());
    }

    if args.check_parity {
        let check_dflash = model.has_dflash2();
        let draft_k = if check_dflash {
            dflash_steps
        } else {
            mtp_steps
        };
        let kind = if check_dflash { "DFlash2" } else { "MTP" };

        let mut plain = Vec::with_capacity(steps);
        let mut tok = model.prefill(&prompt)?;
        plain.push(tok);
        for _ in 1..steps {
            tok = model.step(tok)?;
            plain.push(tok);
        }
        model.reset()?;
        let mut spec = Vec::with_capacity(steps);
        let mut tok = model.prefill(&prompt)?;
        spec.push(tok);
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut rounds = 0usize;
        while spec.len() < steps {
            let res = if check_dflash {
                model.spec_step_dflash2(tok, draft_k, Sampling::GREEDY)?
            } else {
                model.spec_step(tok, draft_k, Sampling::GREEDY)?
            };
            total_drafted += res.drafted;
            total_accepted += res.accepted;
            rounds += 1;
            tok = *res.tokens.last().expect("non-empty spec tokens");
            spec.extend_from_slice(&res.tokens);
        }
        spec.truncate(steps);
        let mismatch = plain.iter().zip(spec.iter()).position(|(a, b)| a != b);
        eprintln!(
            "{kind} greedy parity ({steps} tokens, K={draft_k}): rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), tok/round={:.2}",
            100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
            ((steps - 1) as f64) / (rounds.max(1) as f64),
        );
        if let Some(pos) = mismatch {
            bail!(
                "{kind} greedy mismatch at token {pos}: plain={} vs spec={}\nplain={:?}\nspec={:?}",
                plain[pos],
                spec[pos],
                &plain[..plain.len().min(pos + 8)],
                &spec[..spec.len().min(pos + 8)],
            );
        }
        eprintln!("GREEDY PARITY OK: 100% bit-exact match across all {steps} tokens!");

        // Also verify coupled Gumbel-max sampling parity for both DFlash 2 and bundled MTP.
        {
            let sample_steps = steps.min(32);
            let sampling = Sampling::new(0.7, 20, 0.95, 0.0, 42)?;
            model.reset()?;
            let mut plain_s = Vec::with_capacity(sample_steps);
            let mut tok = model.prefill_sampled(&prompt, sampling)?;
            plain_s.push(tok);
            for _ in 1..sample_steps {
                tok = model.step_sampled(tok, sampling)?;
                plain_s.push(tok);
            }
            model.reset()?;
            let mut spec_s = Vec::with_capacity(sample_steps);
            let mut tok = model.prefill_sampled(&prompt, sampling)?;
            spec_s.push(tok);
            let mut s_drafted = 0usize;
            let mut s_accepted = 0usize;
            let mut s_rounds = 0usize;
            while spec_s.len() < sample_steps {
                let res = if check_dflash {
                    model.spec_step_dflash2(tok, draft_k, sampling)?
                } else {
                    model.spec_step(tok, draft_k, sampling)?
                };
                s_drafted += res.drafted;
                s_accepted += res.accepted;
                s_rounds += 1;
                tok = *res.tokens.last().expect("non-empty spec tokens");
                spec_s.extend_from_slice(&res.tokens);
            }
            spec_s.truncate(sample_steps);
            let smismatch = plain_s.iter().zip(spec_s.iter()).position(|(a, b)| a != b);
            eprintln!(
                "{kind} coupled-sampling parity ({sample_steps} tokens, K={draft_k}, T=0.7): rounds={s_rounds}, accepted={s_accepted}/{s_drafted} ({:.1}%), tok/round={:.2}",
                100.0 * (s_accepted as f64) / (s_drafted.max(1) as f64),
                ((sample_steps - 1) as f64) / (s_rounds.max(1) as f64),
            );
            if let Some(pos) = smismatch {
                bail!(
                    "{kind} coupled-sampling mismatch at token {pos}: plain={} vs spec={}\nplain={:?}\nspec={:?}",
                    plain_s[pos],
                    spec_s[pos],
                    &plain_s[..plain_s.len().min(pos + 8)],
                    &spec_s[..spec_s.len().min(pos + 8)],
                );
            }
            eprintln!(
                "COUPLED SAMPLING PARITY OK: 100% bit-exact match across all {sample_steps} tokens!"
            );
        }
        model.reset()?;
    }

    if args.check_batch_parity || args.batch > 1 {
        let b = args.batch.max(2);
        let batch_spec = use_mtp && model.has_mtp();
        let batch_k = if batch_spec {
            let max_k = (MAX_QWEN4_BATCH_VERIFY / b).saturating_sub(1);
            ensure!(
                max_k >= 1,
                "batch B={b} exceeds MAX_QWEN4_BATCH_VERIFY/2 ({})",
                MAX_QWEN4_BATCH_VERIFY / 2
            );
            let k = args.mtp_steps.unwrap_or(3.min(max_k));
            ensure!(
                b * (k + 1) <= MAX_QWEN4_BATCH_VERIFY,
                "batch B={b} x (K+1)={} exceeds MAX_QWEN4_BATCH_VERIFY ({MAX_QWEN4_BATCH_VERIFY})",
                k + 1
            );
            model.reserve_batch_spec(b, k)?;
            k
        } else {
            model.reserve_batch(b)?;
            0
        };
        let mem_b = gpu.memory()?;
        if batch_spec {
            eprintln!(
                "reserved batch-spec B={b} K={batch_k} (verify_rows={}) | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
                b * (batch_k + 1),
                mem_b.free as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.total as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            eprintln!(
                "reserved batch B={b} | VRAM free {:.2}/{:.2} GiB (pool used {:.2} GiB)",
                mem_b.free as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.total as f64 / (1024.0 * 1024.0 * 1024.0),
                mem_b.pool_used as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let mut slot_prompts: Vec<Vec<u32>> = Vec::with_capacity(b);
        for s in 0..b {
            let mut p = prompt.clone();
            for k in 0..=s {
                p.push(1000 + u32::try_from((s * 37 + k * 13) % 4096)?);
            }
            slot_prompts.push(p);
        }

        if args.check_batch_parity {
            let parity_steps = steps.min(32);
            let mut refs: Vec<Vec<u32>> = Vec::with_capacity(b);
            for p in &slot_prompts {
                model.reset()?;
                let mut seq = Vec::with_capacity(parity_steps);
                let mut tok = model.prefill(p)?;
                seq.push(tok);
                for _ in 1..parity_steps {
                    tok = model.step(tok)?;
                    seq.push(tok);
                }
                refs.push(seq);
            }

            let slots: Vec<usize> = (0..b).collect();
            let samplings = vec![Sampling::GREEDY; b];
            let mut cur = Vec::with_capacity(b);
            let mut got: Vec<Vec<u32>> = (0..b).map(|_| Vec::with_capacity(parity_steps)).collect();
            for (s, p) in slot_prompts.iter().enumerate() {
                let first = model.prefill_slot(s, p, Sampling::GREEDY)?;
                cur.push(first);
                got[s].push(first);
            }
            if batch_spec {
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut rounds = 0usize;
                while got.iter().any(|g| g.len() < parity_steps) {
                    let step_out = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                    rounds += 1;
                    for (s, r) in step_out.into_iter().enumerate() {
                        total_drafted += r.drafted;
                        total_accepted += r.accepted;
                        cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                        got[s].extend_from_slice(&r.tokens);
                    }
                }
                for s in 0..b {
                    got[s].truncate(parity_steps);
                    ensure!(
                        got[s] == refs[s],
                        "batch-spec greedy parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                        got[s],
                        refs[s]
                    );
                }
                eprintln!(
                    "batch-spec greedy parity PASS: B={b} K={batch_k} x {parity_steps} steps ({rounds} rounds, acc={total_accepted}/{total_drafted} = {:.1}%) 100% bit-exact",
                    100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                );

                // Coupled sampling parity (T=0.7) for batched speculative decoding.
                let s_steps = parity_steps.min(24);
                let samp = Sampling::new(0.7, 20, 0.95, 0.0, 42)?;
                let mut refs_s: Vec<Vec<u32>> = Vec::with_capacity(b);
                for p in &slot_prompts {
                    model.reset()?;
                    let mut seq = Vec::with_capacity(s_steps);
                    let mut tok = model.prefill_sampled(p, samp)?;
                    seq.push(tok);
                    for _ in 1..s_steps {
                        tok = model.step_sampled(tok, samp)?;
                        seq.push(tok);
                    }
                    refs_s.push(seq);
                }
                let samplings_s = vec![samp; b];
                let mut cur_s = Vec::with_capacity(b);
                let mut got_s: Vec<Vec<u32>> =
                    (0..b).map(|_| Vec::with_capacity(s_steps)).collect();
                for (s, p) in slot_prompts.iter().enumerate() {
                    let first = model.prefill_slot(s, p, samp)?;
                    cur_s.push(first);
                    got_s[s].push(first);
                }
                let mut s_drafted = 0usize;
                let mut s_accepted = 0usize;
                let mut s_rounds = 0usize;
                while got_s.iter().any(|g| g.len() < s_steps) {
                    let step_out = model.step_batch_spec(&slots, &cur_s, batch_k, &samplings_s)?;
                    s_rounds += 1;
                    for (s, r) in step_out.into_iter().enumerate() {
                        s_drafted += r.drafted;
                        s_accepted += r.accepted;
                        cur_s[s] = *r.tokens.last().expect("non-empty spec tokens");
                        got_s[s].extend_from_slice(&r.tokens);
                    }
                }
                for s in 0..b {
                    got_s[s].truncate(s_steps);
                    ensure!(
                        got_s[s] == refs_s[s],
                        "batch-spec coupled-sampling parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                        got_s[s],
                        refs_s[s]
                    );
                }
                eprintln!(
                    "batch-spec coupled-sampling parity PASS: B={b} K={batch_k} x {s_steps} steps T=0.7 ({s_rounds} rounds, acc={s_accepted}/{s_drafted} = {:.1}%) 100% bit-exact",
                    100.0 * (s_accepted as f64) / (s_drafted.max(1) as f64),
                );
            } else {
                for _ in 1..parity_steps {
                    cur = model.step_batch(&slots, &cur, &samplings)?;
                    for (s, &tok) in cur.iter().enumerate() {
                        got[s].push(tok);
                    }
                }
                for s in 0..b {
                    ensure!(
                        got[s] == refs[s],
                        "batch parity mismatch on slot {s}/{b}:\n  got={:?}\n  ref={:?}",
                        got[s],
                        refs[s]
                    );
                }
                eprintln!(
                    "batch parity PASS: B={b} x {parity_steps} steps (heterogeneous prompts) 100% bit-exact"
                );
            }
        }

        if args.batch > 1 {
            let slots: Vec<usize> = (0..b).collect();
            let batch_sampling = if args.temp > 0.0 {
                Sampling::new(args.temp, args.top_k, args.top_p, 0.0, args.seed)?
            } else {
                Sampling::GREEDY
            };
            let samplings = vec![batch_sampling; b];
            // Keep real prompts intact for speculative throughput (appending random tokens
            // after `<think>` breaks natural continuation and acceptance rates). Parity
            // checks above still exercise fully heterogeneous per-slot prompt lengths.
            let bench_prompts: Vec<&[u32]> = if batch_spec {
                vec![prompt.as_slice(); b]
            } else {
                slot_prompts.iter().map(Vec::as_slice).collect()
            };
            let t_pre = Instant::now();
            let mut cur = Vec::with_capacity(b);
            for (s, p) in bench_prompts.iter().enumerate() {
                cur.push(model.prefill_slot(s, p, batch_sampling)?);
            }
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
            let total_pre_toks: usize = bench_prompts.iter().map(|p| p.len()).sum();
            eprintln!(
                "batch prefill B={b} ({total_pre_toks} tokens) in {pre_ms:.2} ms ({:.1} tok/s)",
                (total_pre_toks as f64) / (pre_ms * 1e-3),
            );
            if batch_spec {
                if steps > 1 {
                    // Warm up batched MTP + batched verify CUDA graphs.
                    let res = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                    for (s, r) in res.into_iter().enumerate() {
                        cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                    }
                }
                let target_total = steps.saturating_sub(2) * b;
                let mut emitted_total = 0usize;
                let mut drafted_total = 0usize;
                let mut accepted_total = 0usize;
                let mut rounds = 0usize;
                let t_dec = Instant::now();
                while emitted_total < target_total {
                    let res = model.step_batch_spec(&slots, &cur, batch_k, &samplings)?;
                    rounds += 1;
                    for (s, r) in res.into_iter().enumerate() {
                        emitted_total += r.tokens.len();
                        drafted_total += r.drafted;
                        accepted_total += r.accepted;
                        cur[s] = *r.tokens.last().expect("non-empty spec tokens");
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                if rounds > 0 {
                    let ms_per_round = (dec_s * 1e3) / (rounds as f64);
                    let tok_per_round = (emitted_total as f64) / ((rounds * b) as f64);
                    let acc_pct = 100.0 * (accepted_total as f64) / (drafted_total.max(1) as f64);
                    eprintln!(
                        "batch spec decode B={b} K={batch_k}: {rounds} rounds ({emitted_total} toks, acc={accepted_total}/{drafted_total} {acc_pct:.1}%, {tok_per_round:.2} tok/round/stream) in {:.2} ms ({:.1} tok/s total, {:.1} tok/s/stream, {ms_per_round:.2} ms/round)",
                        dec_s * 1e3,
                        (emitted_total as f64) / dec_s,
                        (emitted_total as f64) / (dec_s * (b as f64)),
                    );
                }
            } else {
                if steps > 1 {
                    cur = model.step_batch(&slots, &cur, &samplings)?;
                }
                let timed_steps = steps.saturating_sub(2);
                let t_dec = Instant::now();
                for _ in 0..timed_steps {
                    cur = model.step_batch(&slots, &cur, &samplings)?;
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                if timed_steps > 0 {
                    let total_toks = timed_steps * b;
                    let ms_per_step = (dec_s * 1e3) / (timed_steps as f64);
                    eprintln!(
                        "batch decode B={b}: {timed_steps} steps ({total_toks} toks) in {:.2} ms ({:.1} tok/s total, {:.1} tok/s/stream, {ms_per_step:.2} ms/step)",
                        dec_s * 1e3,
                        (total_toks as f64) / dec_s,
                        (timed_steps as f64) / dec_s,
                    );
                }
            }
            return Ok(());
        }
        model.reset()?;
    }

    let sampling = if args.temp > 0.0 {
        Sampling::new(args.temp, args.top_k, args.top_p, 0.0, args.seed)?
    } else {
        Sampling::GREEDY
    };

    let t_pre = Instant::now();
    let mut next = if sampling.is_greedy() {
        model.prefill(&prompt)?
    } else {
        model.prefill_sampled(&prompt, sampling)?
    };
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "prefill {} tokens in {pre_ms:.2} ms ({:.1} tok/s) -> first token {next}",
        prompt.len(),
        (prompt.len() as f64) / (pre_ms * 1e-3),
    );

    if let Some(path) = args.dump_logits {
        let logits = model.logits_f32()?;
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, &bytes)
            .with_context(|| format!("writing logits to {}", path.display()))?;
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("top-5 prefill logits: {:?}", &indexed[..5]);
    }

    let mut generated = Vec::with_capacity(steps);
    generated.push(next);

    if model.has_dflash2() {
        model.warmup_dflash2_graphs(dflash_steps, sampling)?;
        if generated.len() < steps {
            let res = model.spec_step_dflash2(next, dflash_steps, sampling)?;
            next = *res.tokens.last().expect("non-empty spec tokens");
            generated.extend_from_slice(&res.tokens);
        }
        let start_len = generated.len();
        let t_dec = Instant::now();
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut rounds = 0usize;
        while generated.len() < steps {
            let res = model.spec_step_dflash2(next, dflash_steps, sampling)?;
            total_drafted += res.drafted;
            total_accepted += res.accepted;
            rounds += 1;
            next = *res.tokens.last().expect("non-empty spec tokens");
            generated.extend_from_slice(&res.tokens);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let timed_toks = generated.len().saturating_sub(start_len);
        if timed_toks > 0 {
            eprintln!(
                "DFlash2 decode (K={dflash_steps}, causal={resolved_dflash_causal}): {timed_toks} toks in {:.2} ms ({:.1} tok/s, {:.2} ms/tok) | rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), avg={:.2} tok/round",
                dec_s * 1e3,
                (timed_toks as f64) / dec_s,
                (dec_s * 1e3) / (timed_toks as f64),
                100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                (timed_toks as f64) / (rounds.max(1) as f64),
            );
        }
        generated.truncate(steps);
    } else if use_mtp {
        model.warmup_mtp_graphs(mtp_steps, sampling)?;
        if generated.len() < steps {
            let res = model.spec_step(next, mtp_steps, sampling)?;
            next = *res.tokens.last().expect("non-empty spec tokens");
            generated.extend_from_slice(&res.tokens);
        }
        let start_len = generated.len();
        let t_dec = Instant::now();
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut rounds = 0usize;
        let mut k_hist = [0usize; MAX_QWEN4_VERIFY];
        while generated.len() < steps {
            let res = model.spec_step(next, mtp_steps, sampling)?;
            total_drafted += res.drafted;
            total_accepted += res.accepted;
            k_hist[res.drafted.min(MAX_QWEN4_VERIFY - 1)] += 1;
            rounds += 1;
            next = *res.tokens.last().expect("non-empty spec tokens");
            generated.extend_from_slice(&res.tokens);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let timed_toks = generated.len().saturating_sub(start_len);
        if timed_toks > 0 {
            let mode_tag = if mtp_adaptive { "adaptive" } else { "fixed" };
            eprintln!(
                "MTP decode (K_max={mtp_steps}, {mode_tag}): {timed_toks} toks in {:.2} ms ({:.1} tok/s, {:.2} ms/tok) | rounds={rounds}, accepted={total_accepted}/{total_drafted} ({:.1}%), avg_k={:.2}, avg={:.2} tok/round",
                dec_s * 1e3,
                (timed_toks as f64) / dec_s,
                (dec_s * 1e3) / (timed_toks as f64),
                100.0 * (total_accepted as f64) / (total_drafted.max(1) as f64),
                (total_drafted as f64) / (rounds.max(1) as f64),
                (timed_toks as f64) / (rounds.max(1) as f64),
            );
            if mtp_adaptive && let Some(st) = model.mtp_adaptive_stats() {
                let hist_str = k_hist
                    .iter()
                    .enumerate()
                    .filter(|&(_, &c)| c > 0)
                    .map(|(k, &c)| format!("{k}:{c}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                eprintln!(
                    "  MTP adaptive: k_hist=[{hist_str}] | timing(ms): dec1={:.2} v2={:.2} slope={:.2} draft={:.2} commit={:.2} | rate={:.3} tok/ms",
                    st.t_decode_1_ms,
                    st.t_verify_base_ms,
                    st.t_verify_slope_ms,
                    st.t_draft_ms,
                    st.t_phase_c_ms,
                    st.global_tok_per_ms,
                );
            }
            if let Some(lu) = model.prompt_lookup_stats()
                && lu.rounds > 0
            {
                eprintln!(
                    "  Prompt lookup: rounds={}, accepted={}/{} ({:.1}%)",
                    lu.rounds,
                    lu.accepted,
                    lu.drafted,
                    100.0 * (lu.accepted as f64) / (lu.drafted.max(1) as f64),
                );
            }
            if let Some((branched, wins)) = model.mtp_tree_stats()
                && branched > 0
            {
                eprintln!(
                    "  Tree leaf: branched={branched}, leaf_wins={wins} ({:.1}%)",
                    100.0 * (wins as f64) / (branched as f64),
                );
            }
        }
        generated.truncate(steps);
    } else {
        if steps > 1 {
            next = model.step_sampled(next, sampling)?;
            generated.push(next);
        }

        let t_dec = Instant::now();
        for _ in 2..steps {
            next = model.step_sampled(next, sampling)?;
            generated.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let timed_steps = steps.saturating_sub(2);
        if timed_steps > 0 {
            eprintln!(
                "decode {timed_steps} steps in {:.2} ms ({:.1} tok/s, {:.2} ms/tok)",
                dec_s * 1e3,
                (timed_steps as f64) / dec_s,
                (dec_s * 1e3) / (timed_steps as f64),
            );
        }
    }
    println!(
        "generated_ids={}",
        generated
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    Ok(())
}

fn run_muse_glimmer_cuda(args: &Args) -> Result<()> {
    let (tok, prompt_ids) = load_muse_glimmer_prompt(args)?;
    let kv_mode = if args.kv == "bf16" {
        MuseGlimmerKvMode::Bf16
    } else {
        MuseGlimmerKvMode::Nvfp4
    };
    let batch = if args.check_batch_parity {
        args.batch.max(2)
    } else {
        args.batch.max(1)
    };
    let capacity = args
        .capacity
        .unwrap_or_else(|| ((prompt_ids.len() + args.steps + 64) * batch).max(4096));

    let mut model = MuseGlimmerCudaModel::new_batched(
        &args.model_dir,
        args.dflash.as_deref(),
        kv_mode,
        capacity,
        batch,
    )?;
    run_muse_glimmer_bench(args, &tok, &prompt_ids, capacity, batch, &mut model)
}
