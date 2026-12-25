//! Single-node Apple Silicon Metal benchmark runner for DeepSeek-V4.1 checkpoints.

#![cfg(target_os = "macos")]

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read as _, Write as _},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context as _, Result};
use siphon::SamplingParams;
use siphon_runtime::dsv41::{Dsv41Config, Dsv41MetalOptions, Dsv41SpecMode};

use super::{
    Args,
    dsv41_control::{Dsv41ControlBackend, serve_dsv41_control_sock},
    dsv41_runner::resolve_dsv41_spec_options,
};

#[expect(
    clippy::too_many_lines,
    reason = "single-node Metal DeepSeek-V4.1 PPL, batched, control-sock, and speculative runner"
)]
pub(super) fn run_dsv41_metal_bench(
    args: &Args,
    cfg: &Dsv41Config,
    tokenizer: Option<&tokenizers::Tokenizer>,
    prompt_ids: &[u32],
    sampling: SamplingParams,
    engram_cache_bytes: usize,
    metal_opts: Dsv41MetalOptions,
) -> Result<()> {
    use siphon_runtime::dsv41::{
        Dsv41CaptureOpts, Dsv41MetalBatchSession, Dsv41MetalEngine, Dsv41MetalSpecSession,
    };
    let is_eval_ppl =
        args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some();
    let mut metal_opts = metal_opts;
    if is_eval_ppl {
        metal_opts.load_dspark = false;
    }
    let engine = Arc::new(Dsv41MetalEngine::load_dir_streaming_with_options(
        &args.model_dir,
        0,
        cfg.num_hidden_layers,
        engram_cache_bytes,
        metal_opts,
    )?);
    if is_eval_ppl {
        anyhow::ensure!(
            prompt_ids.len() >= 2,
            "--eval-ppl requires at least 2 prompt tokens"
        );
        eprintln!("{}", engine.mem_stats(None, None).format_summary());
        let mut state = engine.new_state()?;
        let mut writer = match args.save_ref_logprobs.as_deref() {
            Some(p) => Some(BufWriter::new(
                File::create(p).with_context(|| format!("creating {}", p.display()))?,
            )),
            None => None,
        };
        let mut reader = match args.compare_ref_logprobs.as_deref() {
            Some(p) => Some(BufReader::new(
                File::open(p).with_context(|| format!("opening {}", p.display()))?,
            )),
            None => None,
        };
        let n_pos = prompt_ids.len() - 1;
        let t0 = Instant::now();
        let mut nll_sum = 0.0_f64;
        let mut ent_sum = 0.0_f64;
        let mut ref_nll_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut kl_max = 0.0_f64;
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;
        let mut lp_buf: Vec<f32> = Vec::new();
        let mut ref_raw: Vec<u8> = Vec::new();
        let chunk_size = 256usize;
        let mut pos = 0usize;
        while pos < n_pos {
            let end = (pos + chunk_size).min(n_pos);
            let out = engine.forward_tokens_metal(
                &mut state,
                &prompt_ids[pos..end],
                pos,
                &Dsv41CaptureOpts {
                    full_logits: true,
                    ..Dsv41CaptureOpts::default()
                },
            )?;
            let all_logits = out
                .logits
                .as_deref()
                .context("missing full logits from Dsv41MetalEngine")?;
            let v_len = cfg.vocab_size;
            if lp_buf.len() != v_len {
                lp_buf.resize(v_len, 0.0);
                ref_raw.resize(v_len * 4, 0);
            }
            for local in 0..(end - pos) {
                let row = &all_logits[local * v_len..(local + 1) * v_len];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0_f64;
                for &l in row {
                    sum_exp += f64::from(l - max_l).exp();
                }
                let lse = f64::from(max_l) + sum_exp.ln();
                let mut ent = 0.0_f64;
                let mut best_q_idx = 0usize;
                let mut best_q_val = f32::NEG_INFINITY;
                for (v, &l) in row.iter().enumerate() {
                    let lp = f64::from(l) - lse;
                    let lp32 = lp as f32;
                    lp_buf[v] = lp32;
                    ent -= lp.exp() * lp;
                    if lp32 > best_q_val {
                        best_q_val = lp32;
                        best_q_idx = v;
                    }
                }
                let target = prompt_ids[pos + local + 1] as usize;
                nll_sum += -f64::from(lp_buf[target]);
                ent_sum += ent;
                if let Some(w) = writer.as_mut() {
                    for &lp32 in &lp_buf {
                        w.write_all(&lp32.to_le_bytes())?;
                    }
                }
                if let Some(r) = reader.as_mut() {
                    r.read_exact(&mut ref_raw)?;
                    let mut kl = 0.0_f64;
                    let mut top5: [(f32, usize); 5] = [(f32::NEG_INFINITY, 0); 5];
                    for (v, &chunk) in ref_raw.as_chunks::<4>().0.iter().enumerate() {
                        let r_lp = f32::from_le_bytes(chunk);
                        let r_lp64 = f64::from(r_lp);
                        let q_lp64 = f64::from(lp_buf[v]);
                        kl += r_lp64.exp() * (r_lp64 - q_lp64);
                        if r_lp > top5[4].0 {
                            top5[4] = (r_lp, v);
                            let mut k = 4;
                            while k > 0 && top5[k].0 > top5[k - 1].0 {
                                top5.swap(k, k - 1);
                                k -= 1;
                            }
                        }
                        if v == target {
                            ref_nll_sum += -r_lp64;
                        }
                    }
                    let kl = kl.max(0.0);
                    kl_sum += kl;
                    kl_max = kl_max.max(kl);
                    if best_q_idx == top5[0].1 {
                        top1_ok += 1;
                    }
                    if top5.iter().any(|&(_, idx)| idx == best_q_idx) {
                        top5_ok += 1;
                    }
                }
            }
            pos = end;
        }
        if let Some(mut w) = writer {
            w.flush()?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let mean_nll = nll_sum / n_pos as f64;
        let ppl = mean_nll.exp();
        let mean_ent = ent_sum / n_pos as f64;
        println!(
            "EvalPPL (DeepSeek-V4.1 Metal): {n_pos} positions in {dt:.2}s ({:.1} tok/s) | NLL={mean_nll:.5} | PPL={ppl:.4} | H={mean_ent:.4}",
            n_pos as f64 / dt.max(1e-9),
        );
        if reader.is_some() {
            let ref_ppl = (ref_nll_sum / n_pos as f64).exp();
            let mean_kl = kl_sum / n_pos as f64;
            println!(
                "  vs ref: PPL_ref={ref_ppl:.4} PPL_test={ppl:.4} delta_PPL={:+.4} | mean_KL={mean_kl:.6} max_KL={kl_max:.4} | top1={:.2}% top5={:.2}%",
                ppl - ref_ppl,
                100.0 * top1_ok as f64 / n_pos as f64,
                100.0 * top5_ok as f64 / n_pos as f64,
            );
        }
        return Ok(());
    }
    if args.batch > 1 {
        let bsz = args.batch;
        let mut batch = Dsv41MetalBatchSession::new(Arc::clone(&engine), bsz)?;
        let t_pre = Instant::now();
        let first0 = batch.prefill_stream(0, prompt_ids)?;
        let pre_dt = t_pre.elapsed().as_secs_f64();
        for b in 1..bsz {
            batch.clone_stream_state(0, b)?;
        }
        let (kv_b, sc_b) = batch.kv_and_scratch_bytes();
        eprintln!(
            "{} | batch B={bsz} kv={:.2} GiB scratch={:.2} GiB",
            engine.mem_stats(None, None).format_summary(),
            kv_b as f64 / (1024.0 * 1024.0 * 1024.0),
            sc_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        let mut cur_toks = vec![first0; bsz];
        let mut history0 = vec![first0];
        let decode_steps = args.steps.saturating_sub(1);
        let t_dec = Instant::now();
        for _ in 0..decode_steps {
            cur_toks = batch.step_batch_greedy(&cur_toks)?;
            history0.push(cur_toks[0]);
        }
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let total_toks = decode_steps * bsz;
        let agg_tps = total_toks as f64 / dec_dt.max(1e-9);
        let per_stream_tps = decode_steps as f64 / dec_dt.max(1e-9);
        let ms_per_step = dec_dt * 1e3 / decode_steps.max(1) as f64;
        println!(
            "DeepSeek-V4.1 Metal Batched (B={bsz}, kv_nvfp4={}, int8_lm_head={}) | Prefill(1x): {} tok in {:.3}s ({:.1} tok/s) | Decode: {} steps x B={} = {} tok in {:.3}s | {:.2} tok/s agg ({:.2} tok/s/stream, {:.2} ms/step)",
            metal_opts.kv_nvfp4,
            metal_opts.int8_lm_head,
            prompt_ids.len(),
            pre_dt,
            prompt_ids.len() as f64 / pre_dt.max(1e-9),
            decode_steps,
            bsz,
            total_toks,
            dec_dt,
            agg_tps,
            per_stream_tps,
            ms_per_step,
        );
        if args.check_batch_parity {
            let mut ref_sess = Dsv41MetalSpecSession::new(engine, Dsv41SpecMode::None)?;
            let ref_first = ref_sess.prefill(prompt_ids)?;
            let mut ref_hist = vec![ref_first];
            while ref_hist.len() < args.steps {
                let c = ref_sess.step_round(args.steps - ref_hist.len())?;
                ref_hist.extend_from_slice(&c);
            }
            ref_hist.truncate(args.steps);
            anyhow::ensure!(
                history0 == ref_hist,
                "batch parity mismatch: batch[0]={history0:?} != single={ref_hist:?}"
            );
            println!(
                "Batch parity check PASSED (exact match across {args_steps} tokens)!",
                args_steps = ref_hist.len()
            );
        }
        return Ok(());
    }
    let (spec_mode, spec_policy, _pipespec_override) =
        resolve_dsv41_spec_options(&args.spec, false, engine.has_dspark())?;
    let has_dspark = engine.has_dspark();
    let mut session = Dsv41MetalSpecSession::new(Arc::clone(&engine), spec_mode)?
        .with_sampling(sampling, args.seed)
        .with_verify_policy(spec_policy);
    eprintln!("{}", session.mem_stats().format_summary());
    if let Some(ref sock_path) = args.control_sock {
        return serve_dsv41_control_sock(
            sock_path,
            Dsv41ControlBackend::Metal(Box::new(session)),
            tokenizer,
            prompt_ids,
            false,
            has_dspark,
            cfg.bos_token_id,
        );
    }
    let t_pre = Instant::now();
    let first = session.prefill(prompt_ids)?;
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
        "DeepSeek-V4.1 Metal ({spec_mode:?}, kv_nvfp4={}, int8_lm_head={}) | Prefill: {} tok in {:.3}s ({:.1} tok/s) | Decode: {} tok in {:.3}s ({:.2} tok/s) | rounds={} accept={}/{} ({:.2} tok/round) | timing: {}",
        metal_opts.kv_nvfp4,
        metal_opts.int8_lm_head,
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
    if let Some(lru) = engine.expert_lru_stats() {
        println!("{}", lru.summary_line());
    }
    if args.prompt.is_some()
        && let Some(tok) = tokenizer
        && let Ok(text) = tok.decode(&generated, false)
    {
        println!("Output: {text}");
    }
    Ok(())
}
