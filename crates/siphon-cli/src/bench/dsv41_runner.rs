//! DeepSeek-V4.1-Flash benchmark runner across CUDA, Metal, CPU, and remote PP.

use std::time::Instant;

use anyhow::{Context as _, Result, bail, ensure};
use siphon::{DecoderArchSpec, SamplingParams};
use siphon_runtime::host_sampling::sample_logits_host;

use super::{
    Args,
    common::parse_tokens_file,
    dsv41_control::{Dsv41ControlBackend, encode_dsv41_prompt_text, serve_dsv41_control_sock},
};

/// Resolves `--spec <MODE>[:relaxed[=ALPHA]][:pipespec|:nopipespec]` for DeepSeek-V4.1.
pub(super) fn resolve_dsv41_spec_options(
    raw: &str,
    has_dfly2: bool,
    has_dspark: bool,
) -> Result<(
    siphon_runtime::dsv41::Dsv41SpecMode,
    siphon_runtime::dsv41::Dsv41VerifyPolicy,
    Option<bool>,
)> {
    use siphon_runtime::dsv41::{Dsv41SpecMode, Dsv41VerifyPolicy};
    let lower = raw.trim().to_ascii_lowercase();
    let mut parts = lower.split(':');
    let mode_str = parts.next().unwrap_or("");
    let mut policy = Dsv41VerifyPolicy::Exact;
    let mut pipespec_override: Option<bool> = None;
    for suffix in parts {
        if suffix == "relaxed" {
            policy = Dsv41VerifyPolicy::RELAXED_DEFAULT;
        } else if let Some(alpha_raw) = suffix.strip_prefix("relaxed=") {
            let alpha: f32 = alpha_raw
                .parse()
                .with_context(|| format!("invalid relaxed alpha `{alpha_raw}` in `{raw}`"))?;
            ensure!(
                (0.0..=1.0).contains(&alpha),
                "relaxed alpha must be in [0.0, 1.0], got {alpha}"
            );
            policy = Dsv41VerifyPolicy::Relaxed {
                alpha,
                min_prob: 0.05,
            };
        } else if matches!(
            suffix,
            "pipespec" | "pipespec=1" | "pipespec=on" | "pipespec=true"
        ) {
            pipespec_override = Some(true);
        } else if matches!(
            suffix,
            "nopipespec" | "pipespec=0" | "pipespec=off" | "pipespec=false"
        ) {
            pipespec_override = Some(false);
        } else {
            bail!("unsupported DeepSeek-V4.1 spec suffix `:{suffix}` in `{raw}`");
        }
    }
    let mode = match mode_str {
        "none" => Dsv41SpecMode::None,
        "dspark" => Dsv41SpecMode::DSpark,
        "dspark-tree" => Dsv41SpecMode::DSparkTree,
        "dfly2" => Dsv41SpecMode::DFly2,
        "dflash2" => Dsv41SpecMode::DFlash2,
        "lookup" => Dsv41SpecMode::PromptLookup,
        "dspark+lookup" => Dsv41SpecMode::DSparkWithLookup,
        "dspark-tree+lookup" => Dsv41SpecMode::DSparkTreeWithLookup,
        "dfly2+lookup" => Dsv41SpecMode::DFly2WithLookup,
        "auto" => {
            if has_dspark {
                Dsv41SpecMode::DSparkWithLookup
            } else if has_dfly2 {
                Dsv41SpecMode::DFly2WithLookup
            } else {
                Dsv41SpecMode::None
            }
        }
        other => bail!("unsupported DeepSeek-V4.1 --spec mode `{other}`"),
    };
    Ok((mode, policy, pipespec_override))
}

pub(super) fn format_pipespec_suffix(st: &siphon_runtime::dsv41::Dsv41SpecStats) -> String {
    if st.pipespec_submitted > 0 {
        format!(" | pipespec={}/{}", st.pipespec_hits, st.pipespec_submitted)
    } else {
        String::new()
    }
}

/// Benchmarks a DeepSeek-V4.1-Flash checkpoint on CPU or CUDA GPU, supporting single-node
/// execution, multi-device pipeline parallelism (with Laminar auto-split), and all speculative
/// decoding modes (`none`, `dspark`, `dfly2`, `lookup`, `dspark+lookup`, `dfly2+lookup`, `auto`).
#[expect(
    clippy::too_many_lines,
    reason = "orchestrates DeepSeek-V4.1 prompt parsing, single/PP stage loading, CPU/CUDA dispatch, and spec reporting"
)]
pub(super) fn run_dsv41_bench(
    args: &Args,
    backend: siphon::BackendKind,
    kv_explicit: bool,
) -> Result<()> {
    use siphon_runtime::{
        dsv41::{
            Dfly2Drafter, Dfly2Weights, Dsv41CaptureOpts, Dsv41Config, Dsv41CpuEngine,
            Dsv41ModelWeights, Dsv41SpecMode, Dsv41SpecSession, Dsv41Stage0Client, Dsv41WireFormat,
        },
        engram::resolve_engram_cache_bytes,
    };
    use std::sync::Arc;

    let engram_cache_bytes = resolve_engram_cache_bytes()?;
    let cfg = Dsv41Config::from_dir(&args.model_dir)?;
    let tokenizer: Option<tokenizers::Tokenizer> =
        siphon_runtime::dsv41::remote_shards::read_file_or_http(&args.model_dir, "tokenizer.json")
            .ok()
            .flatten()
            .and_then(|bytes| tokenizers::Tokenizer::from_bytes(&bytes).ok());
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let _ = (
        args.hybrid_vram_gb,
        args.hybrid_slots,
        args.no_hybrid_prefetch,
    );
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let _ = kv_explicit;
    #[cfg(target_os = "macos")]
    let metal_opts = {
        use siphon_runtime::dsv41::Dsv41MetalOptions;
        let mut opts = Dsv41MetalOptions::for_config(&cfg);
        if kv_explicit {
            opts.kv_nvfp4 = args.kv.eq_ignore_ascii_case("nvfp4");
        }
        opts.int8_lm_head = args.lm_head.as_deref() == Some("int8");
        opts.host_embed = !args.gpu_embed;
        if let Some(gb) = args.hybrid_vram_gb {
            ensure!(
                gb.is_finite() && gb >= 0.0,
                "--hybrid-vram-gb must be a non-negative finite number (got {gb})"
            );
            #[expect(
                clippy::cast_sign_loss,
                reason = "gb is validated finite and non-negative above"
            )]
            let bytes = (gb * (1024.0 * 1024.0 * 1024.0)) as u64;
            opts.expert_cache_bytes = Some(bytes);
        }
        opts.expert_cache_slots = args.hybrid_slots;
        opts.expert_cache_prefetch = !args.no_hybrid_prefetch;
        if args.control_sock.is_none()
            && matches!(args.spec.split(':').next(), Some("none" | "lookup"))
        {
            opts.load_dspark = false;
        }
        opts
    };
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    let cuda_opts = {
        use siphon_runtime::dsv41::Dsv41CudaOptions;
        let mut opts = Dsv41CudaOptions::for_config(&cfg);
        if kv_explicit {
            opts.kv_nvfp4 = args.kv.eq_ignore_ascii_case("nvfp4");
        }
        opts.int8_lm_head = args.lm_head.as_deref() == Some("int8");
        opts.host_embed = !args.gpu_embed;
        if let Some(gb) = args.hybrid_vram_gb {
            ensure!(
                gb.is_finite() && gb >= 0.0,
                "--hybrid-vram-gb must be a non-negative finite number (got {gb})"
            );
            #[expect(
                clippy::cast_sign_loss,
                reason = "gb is validated finite and non-negative above"
            )]
            let bytes = (gb * (1024.0 * 1024.0 * 1024.0)) as u64;
            opts.hybrid_moe_vram_bytes = Some(bytes);
        }
        opts.hybrid_expert_slots = args.hybrid_slots;
        opts.hybrid_prefetch = !args.no_hybrid_prefetch;
        // Without `--control-sock`, `--spec none`, `--spec lookup`, `--spec dfly2`, and
        // `--spec dfly2+lookup` skip loading DSpark (`mtp.*`), freeing ~7.4 GiB of VRAM for the
        // hybrid T16 GPU expert LRU cache (or an external DFly-2 drafter).
        if args.control_sock.is_none()
            && matches!(
                args.spec.split(':').next(),
                Some("none" | "lookup" | "dfly2" | "dfly2+lookup")
            )
        {
            opts.reserve_dspark_vram = false;
        }
        if let Some(ref dfly_dir) = args.dfly2
            && let Ok(rd) = std::fs::read_dir(dfly_dir)
        {
            let mut dfly_bytes = 0u64;
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "safetensors")
                    && let Ok(m) = entry.metadata()
                {
                    dfly_bytes = dfly_bytes.saturating_add(m.len());
                }
            }
            if dfly_bytes > 0 {
                opts.extra_vram_reserve_bytes = dfly_bytes.saturating_add(256 * 1024 * 1024);
            }
        }
        opts
    };
    let prompt_ids: Vec<u32> = if let Some(path) = &args.tokens_file {
        parse_tokens_file(path)?
    } else if let Some(toks) = &args.tokens {
        toks.split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .with_context(|| format!("invalid token id `{s}`"))
            })
            .collect::<Result<Vec<_>>>()?
    } else if let Some(text) = &args.prompt
        && let Some(ref tok) = tokenizer
    {
        encode_dsv41_prompt_text(text.as_str(), tok, cfg.bos_token_id)
            .context("encoding --prompt")?
    } else {
        vec![cfg.bos_token_id, 10, 20, 30, 40, 50, 60, 70]
    };
    ensure!(!prompt_ids.is_empty(), "prompt must be non-empty");

    let sampling = SamplingParams {
        temperature: args.temp,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: args.min_p,
        ..SamplingParams::default()
    };

    // Remote 2-host LAN/RDMA Pipeline Parallelism:
    // Host A (`--pp-peers <hostA:port>` / `--stage0-peer <hostA:port>`) runs Stage 0 `[0..cut)` +
    // NVMe Engram; Host B (this coordinator) runs Stage 1 `[cut..N)` + lm_head + ALL spec modes
    // (`Plain`, `DSpark`, `DFly2`, `DFlash2`, `PromptLookup`, `DSparkWithLookup`, `DFly2WithLookup`).
    if !args.pp_peers.is_empty() {
        ensure!(
            args.pp_peers.len() == 1,
            "DeepSeek-V4.1 remote PP expects exactly one Stage-0 worker in --pp-peers (got {:?})",
            args.pp_peers
        );
        let peer_addr = &args.pp_peers[0];
        let wire_fmt = Dsv41WireFormat::from(args.pp_wire_format());
        // If `--layers` is explicitly given, load Stage 1 locally FIRST so Spark A and Spark B
        // stream their 100+ GiB shards from NVMe 100% in parallel (~2x faster cold start!), then
        // connect to Stage 0 (retrying briefly if Stage 0 is still finishing its load).
        let explicit_stage1 = args
            .layers
            .as_ref()
            .map(|raw| crate::worker::parse_layer_range(raw))
            .transpose()?;
        let mut stage0_client_opt = if explicit_stage1.is_none() {
            Some(Dsv41Stage0Client::connect(peer_addr, wire_fmt)?)
        } else {
            None
        };
        let stage1_range = if let Some(range) = explicit_stage1 {
            Some(range)
        } else {
            let remote = stage0_client_opt
                .as_ref()
                .expect("connected when --layers is omitted")
                .remote_info();
            Some((remote.stage_end, cfg.num_hidden_layers))
        };

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if backend == siphon::BackendKind::Cuda {
            use siphon_runtime::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};
            let dev = args.devices.first().copied().unwrap_or(0);
            let engine = Arc::new(Dsv41CudaEngine::load_dir_streaming_with_options(
                &args.model_dir,
                stage1_range,
                engram_cache_bytes,
                dev,
                cuda_opts,
            )?);
            let stage0_client = if let Some(c) = stage0_client_opt.take() {
                c
            } else {
                let deadline = Instant::now() + std::time::Duration::from_secs(300);
                loop {
                    match Dsv41Stage0Client::connect(peer_addr, wire_fmt) {
                        Ok(c) => break c,
                        Err(err) if Instant::now() < deadline => {
                            std::thread::sleep(std::time::Duration::from_secs(1));
                            let _ = err;
                        }
                        Err(err) => return Err(err),
                    }
                }
            };
            let remote = stage0_client.remote_info();
            let (spec_mode, spec_policy, pipespec_override) =
                resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), engine.has_dspark())?;
            if matches!(
                spec_mode,
                Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
            ) {
                ensure!(
                    args.dfly2.is_some(),
                    "--spec {} requires `--dfly2 <PATH>`",
                    args.spec
                );
            }
            let has_dspark = engine.has_dspark();
            let mut session = Dsv41CudaSpecSession::new(engine, spec_mode)?
                .with_stage0_client(stage0_client)?
                .with_sampling(sampling, args.seed)
                .with_verify_policy(spec_policy)
                .with_hybrid_adaptive_draft(!args.mtp_fixed);
            if let Some(en) = pipespec_override {
                session.set_pipespec_enabled(en);
            }
            if let Some(ref dfly_dir) = args.dfly2 {
                session = session.with_cuda_dfly2_dir(dfly_dir)?;
            }
            eprintln!(
                "DeepSeek-V4.1 Remote-PP (Cuda, {spec_mode:?}, wire={}, pipespec={}, kv_nvfp4={}, int8_lm_head={}, host_embed={}): stage0={peer_addr} [{}..{}) + local [{}..{})",
                wire_fmt.as_str(),
                session.pipespec_enabled(),
                cuda_opts.kv_nvfp4,
                cuda_opts.int8_lm_head,
                cuda_opts.host_embed,
                remote.stage_start,
                remote.stage_end,
                remote.stage_end,
                cfg.num_hidden_layers,
            );
            eprintln!("{}", session.mem_stats().format_summary());
            if let Some(hs) = session.hybrid_moe_stats() {
                eprintln!("{}", hs.format_summary());
            }
            if let Some(ref sock_path) = args.control_sock {
                return serve_dsv41_control_sock(
                    sock_path,
                    Dsv41ControlBackend::Cuda(Box::new(session)),
                    tokenizer.as_ref(),
                    &prompt_ids,
                    args.dfly2.is_some(),
                    has_dspark,
                    cfg.bos_token_id,
                );
            }
            let t_pre = Instant::now();
            let first = session.prefill(&prompt_ids)?;
            let pre_dt = t_pre.elapsed().as_secs_f64();
            let mut generated = vec![first];
            let t_dec = Instant::now();
            while generated.len() < args.steps {
                let chunk = session.step_round(args.steps - generated.len())?;
                generated.extend_from_slice(&chunk);
            }
            generated.truncate(args.steps);
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let dec_toks = generated.len().saturating_sub(1);
            let st = session.stats();
            let ps_note = format_pipespec_suffix(&st);
            println!(
                "DeepSeek-V4.1 CUDA Remote-PP ({spec_mode:?}, wire={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}{ps_note}",
                wire_fmt.as_str(),
                prompt_ids.len(),
                pre_dt,
                prompt_ids.len() as f64 / pre_dt.max(1e-9),
                dec_toks,
                dec_dt,
                dec_toks as f64 / dec_dt.max(1e-9),
                st.rounds,
                st.accepted,
                st.drafted,
                st.avg_accept_len(),
                st.format_timing(),
            );
            if let Some(hs) = session.hybrid_moe_stats() {
                println!("{}", hs.format_summary());
            }
            return Ok(());
        }

        let weights = Arc::new(Dsv41ModelWeights::load_dir(
            &args.model_dir,
            stage1_range,
            engram_cache_bytes,
        )?);
        let stage0_client = match stage0_client_opt.take() {
            Some(c) => c,
            None => Dsv41Stage0Client::connect(peer_addr, wire_fmt)?,
        };
        let remote = stage0_client.remote_info();
        let has_dspark = !weights.mtp.is_empty() && cfg.dspark_block_size > 0;
        let (spec_mode, spec_policy, pipespec_override) =
            resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), has_dspark)?;
        let dfly2_weights = args
            .dfly2
            .as_deref()
            .map(Dfly2Weights::load_dir)
            .transpose()?;
        if matches!(
            spec_mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            ensure!(
                dfly2_weights.is_some(),
                "--spec {} requires `--dfly2 <PATH>`",
                args.spec
            );
        }

        let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights))?);
        let mut session = Dsv41SpecSession::new(engine, spec_mode)?
            .with_stage0_client(stage0_client)?
            .with_sampling(sampling, args.seed)
            .with_verify_policy(spec_policy);
        if let Some(en) = pipespec_override {
            session.set_pipespec_enabled(en);
        }
        if let Some(dw) = dfly2_weights {
            let dr = Dfly2Drafter::new(Arc::clone(&weights), dw)?;
            session = session.with_dfly2(dr);
        }
        eprintln!(
            "DeepSeek-V4.1 Remote-PP ({backend:?}, {spec_mode:?}, wire={}, pipespec={}): stage0={peer_addr} [{}..{}) + local [{}..{})",
            wire_fmt.as_str(),
            session.pipespec_enabled(),
            remote.stage_start,
            remote.stage_end,
            weights.stage_start,
            weights.stage_end
        );
        if let Some(ref sock_path) = args.control_sock {
            return serve_dsv41_control_sock(
                sock_path,
                Dsv41ControlBackend::Cpu(Box::new(session)),
                tokenizer.as_ref(),
                &prompt_ids,
                args.dfly2.is_some(),
                has_dspark,
                cfg.bos_token_id,
            );
        }
        let t_pre = Instant::now();
        let first = session.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = vec![first];
        let t_dec = Instant::now();
        while generated.len() < args.steps {
            let chunk = session.step_round(args.steps - generated.len())?;
            generated.extend_from_slice(&chunk);
        }
        generated.truncate(args.steps);
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let st = session.stats();
        let ps_note = format_pipespec_suffix(&st);
        println!(
            "DeepSeek-V4.1 CPU Remote-PP ({spec_mode:?}, wire={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}{ps_note}",
            wire_fmt.as_str(),
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            st.rounds,
            st.accepted,
            st.drafted,
            st.avg_accept_len(),
            st.format_timing(),
        );
        return Ok(());
    }

    let is_pp = args.devices.len() >= 2;
    if is_pp {
        let spec = DecoderArchSpec::from_hf_config_json(&args.model_dir)?;
        let explicit_split = args.parsed_layer_split()?;
        let cpu_ram_bytes = args.parsed_cpu_ram_bytes()?;
        let peer_specs = crate::plan::placement::parse_peer_hardware_specs(&args.peer_specs)?;
        let counts = if explicit_split.is_empty() {
            crate::plan::placement::auto_layer_split(
                &spec,
                args.devices.len(),
                args.capacity.unwrap_or(32_768),
                cpu_ram_bytes,
                &peer_specs,
            )?
        } else {
            explicit_split
        };
        ensure!(
            counts.len() == args.devices.len()
                && counts.iter().sum::<usize>() == cfg.num_hidden_layers,
            "DeepSeek-V4.1 PP layer split {counts:?} must cover {} layers across {} devices",
            cfg.num_hidden_layers,
            args.devices.len()
        );
        let mut ranges = Vec::with_capacity(counts.len());
        let mut cursor = 0usize;
        for c in counts {
            ranges.push((cursor, cursor + c));
            cursor += c;
        }
        eprintln!(
            "DeepSeek-V4.1 PP bench ({backend:?}): devices={:?} stages={ranges:?} steps={}",
            args.devices, args.steps
        );

        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if backend == siphon::BackendKind::Cuda {
            use siphon_runtime::dsv41::Dsv41CudaEngine;
            let mut engines = Vec::with_capacity(ranges.len());
            let mut states = Vec::with_capacity(ranges.len());
            for (&dev, &(s, e)) in args.devices.iter().zip(&ranges) {
                let eng = Dsv41CudaEngine::load_dir_streaming_with_options(
                    &args.model_dir,
                    Some((s, e)),
                    engram_cache_bytes,
                    dev,
                    cuda_opts,
                )?;
                let st = eng.new_state()?;
                engines.push(eng);
                states.push(st);
            }
            let opts = Dsv41CaptureOpts::default();
            let mut rng = args.seed;
            let t_pre = Instant::now();
            let mut boundary = None;
            let mut last_logits = Vec::new();
            for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                let ids = if i == 0 || eng.has_engram() {
                    Some(prompt_ids.as_slice())
                } else {
                    None
                };
                let out = eng.forward_stage_cuda(st, ids, boundary.as_ref(), 0, &opts)?;
                if let Some(l) = out.logits {
                    last_logits = l;
                }
                boundary = Some(out.boundary);
            }
            let pre_dt = t_pre.elapsed().as_secs_f64();
            let mut cur = sample_logits_host(&last_logits, &sampling, &mut rng);
            let mut generated = vec![cur];
            let t_dec = Instant::now();
            for step in 0..args.steps.saturating_sub(1) {
                let pos = prompt_ids.len() + step;
                let mut b = None;
                for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                    let ids = if i == 0 || eng.has_engram() {
                        Some(std::slice::from_ref(&cur))
                    } else {
                        None
                    };
                    let out = eng.forward_stage_cuda(st, ids, b.as_ref(), pos, &opts)?;
                    if let Some(l) = out.logits {
                        last_logits = l;
                    }
                    b = Some(out.boundary);
                }
                cur = sample_logits_host(&last_logits, &sampling, &mut rng);
                generated.push(cur);
            }
            let dec_dt = t_dec.elapsed().as_secs_f64();
            let dec_toks = generated.len().saturating_sub(1);
            println!(
                "DeepSeek-V4.1 CUDA PP ({} stages) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s)",
                engines.len(),
                prompt_ids.len(),
                pre_dt,
                prompt_ids.len() as f64 / pre_dt.max(1e-9),
                dec_toks,
                dec_dt,
                dec_toks as f64 / dec_dt.max(1e-9),
            );
            return Ok(());
        }

        let mut engines = Vec::with_capacity(ranges.len());
        let mut states = Vec::with_capacity(ranges.len());
        for &(s, e) in &ranges {
            let w = Arc::new(Dsv41ModelWeights::load_dir(
                &args.model_dir,
                Some((s, e)),
                engram_cache_bytes,
            )?);
            let eng = Dsv41CpuEngine::new(w)?;
            let st = eng.new_state()?;
            engines.push(eng);
            states.push(st);
        }
        let opts = Dsv41CaptureOpts::default();
        let mut rng = args.seed;
        let t_pre = Instant::now();
        let mut boundary = None;
        let mut last_logits = Vec::new();
        for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
            let ids = if i == 0 || eng.weights().layers.iter().any(|l| l.engram.is_some()) {
                Some(prompt_ids.as_slice())
            } else {
                None
            };
            let out = eng.forward_stage(st, ids, boundary.as_ref(), 0, &opts)?;
            if let Some(l) = out.logits {
                last_logits = l;
            }
            boundary = Some(out.boundary);
        }
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut cur = sample_logits_host(&last_logits, &sampling, &mut rng);
        let mut generated = vec![cur];
        let t_dec = Instant::now();
        for step in 0..args.steps.saturating_sub(1) {
            let pos = prompt_ids.len() + step;
            let mut b = None;
            for (i, (eng, st)) in engines.iter().zip(states.iter_mut()).enumerate() {
                let ids = if i == 0 || eng.weights().layers.iter().any(|l| l.engram.is_some()) {
                    Some(std::slice::from_ref(&cur))
                } else {
                    None
                };
                let out = eng.forward_stage(st, ids, b.as_ref(), pos, &opts)?;
                if let Some(l) = out.logits {
                    last_logits = l;
                }
                b = Some(out.boundary);
            }
            cur = sample_logits_host(&last_logits, &sampling, &mut rng);
            generated.push(cur);
        }
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        println!(
            "DeepSeek-V4.1 CPU PP ({} stages) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s)",
            engines.len(),
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
        );
        return Ok(());
    }

    // Single-node DeepSeek-V4.1 benchmark (CUDA, Apple Silicon Metal, or CPU) with full speculator support.
    #[cfg(target_os = "macos")]
    if backend == siphon::BackendKind::Metal {
        return super::dsv41_metal::run_dsv41_metal_bench(
            args,
            &cfg,
            tokenizer.as_ref(),
            &prompt_ids,
            sampling,
            engram_cache_bytes,
            metal_opts,
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if backend == siphon::BackendKind::Cuda {
        use siphon_runtime::dsv41::{Dsv41CudaEngine, Dsv41CudaSpecSession};
        let dev = args.devices.first().copied().unwrap_or(0);
        let engine = Arc::new(Dsv41CudaEngine::load_dir_streaming_with_options(
            &args.model_dir,
            None,
            engram_cache_bytes,
            dev,
            cuda_opts,
        )?);
        let (spec_mode, spec_policy, pipespec_override) =
            resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), engine.has_dspark())?;
        if matches!(
            spec_mode,
            Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
        ) {
            ensure!(
                args.dfly2.is_some(),
                "--spec {} requires `--dfly2 <PATH>`",
                args.spec
            );
        }
        let has_dspark = engine.has_dspark();
        let mut session = Dsv41CudaSpecSession::new(engine, spec_mode)?
            .with_sampling(sampling, args.seed)
            .with_verify_policy(spec_policy)
            .with_hybrid_adaptive_draft(!args.mtp_fixed);
        if let Some(en) = pipespec_override {
            session.set_pipespec_enabled(en);
        }
        if let Some(ref dfly_dir) = args.dfly2 {
            session = session.with_cuda_dfly2_dir(dfly_dir)?;
        }
        eprintln!("{}", session.mem_stats().format_summary());
        if let Some(hs) = session.hybrid_moe_stats() {
            eprintln!("{}", hs.format_summary());
        }
        if let Some(ref sock_path) = args.control_sock {
            return serve_dsv41_control_sock(
                sock_path,
                Dsv41ControlBackend::Cuda(Box::new(session)),
                tokenizer.as_ref(),
                &prompt_ids,
                args.dfly2.is_some(),
                has_dspark,
                cfg.bos_token_id,
            );
        }
        let t_pre = Instant::now();
        let first = session.prefill(&prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        let mut generated = vec![first];
        let t_dec = Instant::now();
        while generated.len() < args.steps {
            let chunk = session.step_round(args.steps - generated.len())?;
            generated.extend_from_slice(&chunk);
        }
        generated.truncate(args.steps);
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let st = session.stats();
        println!(
            "DeepSeek-V4.1 CUDA ({spec_mode:?}, kv_nvfp4={}, int8_lm_head={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
            cuda_opts.kv_nvfp4,
            cuda_opts.int8_lm_head,
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            dec_toks,
            dec_dt,
            dec_toks as f64 / dec_dt.max(1e-9),
            st.rounds,
            st.accepted,
            st.drafted,
            st.avg_accept_len(),
            st.format_timing(),
        );
        if let Some(hs) = session.hybrid_moe_stats() {
            println!("{}", hs.format_summary());
        }
        if args.prompt.is_some()
            && let Some(ref tok) = tokenizer
            && let Ok(text) = tok.decode(&generated, false)
        {
            println!("Output: {text}");
        }
        return Ok(());
    }

    let weights = Arc::new(Dsv41ModelWeights::load_dir(
        &args.model_dir,
        None,
        engram_cache_bytes,
    )?);
    let has_dspark = !weights.mtp.is_empty() && cfg.dspark_block_size > 0;
    let (spec_mode, spec_policy, pipespec_override) =
        resolve_dsv41_spec_options(&args.spec, args.dfly2.is_some(), has_dspark)?;
    let dfly2_weights = args
        .dfly2
        .as_deref()
        .map(Dfly2Weights::load_dir)
        .transpose()?;
    if matches!(
        spec_mode,
        Dsv41SpecMode::DFly2 | Dsv41SpecMode::DFly2WithLookup
    ) {
        ensure!(
            dfly2_weights.is_some(),
            "--spec {} requires `--dfly2 <PATH>`",
            args.spec
        );
    }

    let engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&weights))?);
    let mut session = Dsv41SpecSession::new(engine, spec_mode)?
        .with_sampling(sampling, args.seed)
        .with_verify_policy(spec_policy);
    if let Some(en) = pipespec_override {
        session.set_pipespec_enabled(en);
    }
    if let Some(dw) = dfly2_weights {
        let dr = Dfly2Drafter::new(Arc::clone(&weights), dw)?;
        session = session.with_dfly2(dr);
    }
    if let Some(ref sock_path) = args.control_sock {
        return serve_dsv41_control_sock(
            sock_path,
            Dsv41ControlBackend::Cpu(Box::new(session)),
            tokenizer.as_ref(),
            &prompt_ids,
            args.dfly2.is_some(),
            has_dspark,
            cfg.bos_token_id,
        );
    }
    let t_pre = Instant::now();
    let first = session.prefill(&prompt_ids)?;
    let pre_dt = t_pre.elapsed().as_secs_f64();
    let mut generated = vec![first];
    let t_dec = Instant::now();
    while generated.len() < args.steps {
        let chunk = session.step_round(args.steps - generated.len())?;
        generated.extend_from_slice(&chunk);
    }
    generated.truncate(args.steps);
    let dec_dt = t_dec.elapsed().as_secs_f64();
    let dec_toks = generated.len().saturating_sub(1);
    let st = session.stats();
    println!(
        "DeepSeek-V4.1 CPU ({spec_mode:?}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
        prompt_ids.len(),
        pre_dt,
        prompt_ids.len() as f64 / pre_dt.max(1e-9),
        dec_toks,
        dec_dt,
        dec_toks as f64 / dec_dt.max(1e-9),
        st.rounds,
        st.accepted,
        st.drafted,
        st.avg_accept_len(),
        st.format_timing(),
    );
    Ok(())
}
