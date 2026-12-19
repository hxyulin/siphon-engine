//! Apple Silicon Metal benchmark runners (`Mistral 5` and `Muse Glimmer 1.5`).

use std::{
    fs::{self, File},
    io::{BufRead as _, BufReader, BufWriter, Write as _},
};

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use siphon::{Mistral5Config, MuseGlimmerKvMode, TekkenTokenizer};
use siphon_runtime::{
    decoder_engine::{DecoderLoadOptions, GenericMetalDecoderModel},
    metal::{
        Mistral5DensePrecision, Mistral5KvPrecision, Mistral5MetalModel, Mistral5MoePrecision,
        mistral5::DEFAULT_PREFILL_CHUNK,
    },
};

use crate::serve::engine::{ArchDispatch, ModelRegistry};

use super::{
    Args,
    common::{
        load_muse_glimmer_prompt, parse_tokens_file, run_generic_decoder_bench,
        run_mistral5_eval_ppl, run_mistral5_one,
    },
};

#[derive(Deserialize)]
struct BatchPromptRow {
    id: serde_json::Value,
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct BatchOutputRow {
    id: serde_json::Value,
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    stop_reason: String,
    text: String,
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "CLI benchmark and batch evaluation loop for macOS Metal in one entrypoint"
)]
pub(super) fn run(args: &Args) -> Result<()> {
    match ModelRegistry::resolve_dir(&args.model_dir) {
        Ok(dispatch @ (ArchDispatch::MuseGlimmer | ArchDispatch::GenericDecoder(_))) => {
            let is_mg = matches!(dispatch, ArchDispatch::MuseGlimmer);
            let kv_mode = if args.kv == "bf16" {
                MuseGlimmerKvMode::Bf16
            } else if args.kv == "nvfp4" || is_mg {
                MuseGlimmerKvMode::Nvfp4
            } else {
                MuseGlimmerKvMode::Bf16
            };
            let batch = if args.check_batch_parity {
                args.batch.clamp(2, 8)
            } else {
                args.batch.clamp(1, 8)
            };
            let dflash_dir = if batch > 1 {
                None
            } else {
                args.dflash.as_deref()
            };
            let prompt_len_est = if is_mg {
                load_muse_glimmer_prompt(args).map_or(256, |(_, ids)| ids.len())
            } else if let Some(ref p) = args.tokens_file {
                parse_tokens_file(p).map_or(256, |ids| ids.len())
            } else {
                256
            };
            let capacity = args
                .capacity
                .unwrap_or_else(|| ((prompt_len_est + args.steps + 64) * batch).max(4096));
            let mut model = GenericMetalDecoderModel::load_with_options(
                &args.model_dir,
                DecoderLoadOptions {
                    capacity,
                    max_batch: batch,
                    kv_mode,
                    dflash_dir,
                },
            )?;
            return run_generic_decoder_bench(args, &mut model);
        }
        Ok(ArchDispatch::Mistral5) => {}
        Ok(other) => {
            bail!(
                "macOS Metal `siphon bench` currently supports Mistral 5, Muse Glimmer 1.5, and standard dense HF models ({}); got '{}'",
                ModelRegistry::supported_dense_arches().join(", "),
                other.label()
            );
        }
        Err(_) if Mistral5Config::is_mistral5_dir(&args.model_dir) => {}
        Err(e) => return Err(e),
    }

    let cfg = Mistral5Config::load(&args.model_dir)?;
    let tok = TekkenTokenizer::load(&args.model_dir)?;
    let default_effort = if args.reasoning_effort == "none" {
        None
    } else {
        Some(args.reasoning_effort.as_str())
    };
    let dense_precision = if args.weights.as_deref() == Some("int8") {
        Mistral5DensePrecision::Int8
    } else if args.fp8_dense || args.weights.as_deref() == Some("fp8") {
        Mistral5DensePrecision::Mxfp8
    } else {
        Mistral5DensePrecision::Bf16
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
    let mtp_enabled = !args.no_mtp && (args.mtp || args.mtp_steps.is_some());

    // Determine capacity ahead of loading weights.
    if let Some(batch_path) = &args.prompts_jsonl {
        let file =
            File::open(batch_path).with_context(|| format!("opening {}", batch_path.display()))?;
        let mut rows = Vec::new();
        for line in BufReader::new(file).lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            rows.push(
                serde_json::from_str::<BatchPromptRow>(trimmed)
                    .with_context(|| format!("parsing JSONL row in {}", batch_path.display()))?,
            );
        }
        let capacity = args.capacity.unwrap_or(8192).max(args.steps + 2048);
        eprintln!("Model: {}", cfg.summary_line());
        let mut model = Mistral5MetalModel::load_with_options(
            &args.model_dir,
            capacity,
            DEFAULT_PREFILL_CHUNK,
            dense_precision,
            kv_precision,
            moe_precision,
        )?;
        let mtp_draft_steps = if mtp_enabled {
            args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
        } else {
            0
        };
        eprintln!(
            "Device: {} | Dense: {:?} | KV: {:?} | MoE: {:?} | MTP: {} | Weights: {:.2} GiB | Batch: {} prompts | Capacity: {capacity}",
            model.device_name(),
            model.dense_precision(),
            model.kv_precision(),
            model.moe_precision(),
            mtp_draft_steps,
            model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            rows.len(),
        );

        let mut out_writer: Option<BufWriter<File>> = match &args.json_out {
            Some(p) => Some(BufWriter::new(
                File::create(p).with_context(|| format!("creating {}", p.display()))?,
            )),
            None => None,
        };

        for (idx, row) in rows.into_iter().enumerate() {
            let eff = match row.reasoning_effort.as_deref() {
                Some("none") => None,
                Some(other) => Some(other),
                None => default_effort,
            };
            let prompt_ids = tok.encode_chat(
                row.system.as_deref().or(args.system.as_deref()),
                &row.prompt,
                eff,
            );
            let max_steps = row.max_tokens.unwrap_or(args.steps);
            if args.eval_ppl
                || args.save_ref_logprobs.is_some()
                || args.compare_ref_logprobs.is_some()
            {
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
                max_steps,
                args.temp,
                args.top_p,
                args.min_p,
                args.seed.wrapping_add(idx as u64),
                mtp_draft_steps,
            )?;
            let gen_ids = stats.tokens;
            let prefill_ms = stats.prefill_ms;
            let decode_ms = stats.decode_ms;
            let stop_reason = stats.stop_reason;
            let decode_steps = gen_ids.len().saturating_sub(1);
            let prefill_tok_s = if prefill_ms > 0.0 {
                prompt_ids.len() as f64 / (prefill_ms / 1000.0)
            } else {
                0.0
            };
            let decode_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
                decode_steps as f64 / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let text = tok.decode(&gen_ids, true);
            let mtp_note = if stats.mtp_rounds > 0 {
                let avg_tok = decode_steps as f64 / stats.mtp_rounds as f64;
                let acc_pct = if stats.mtp_drafted > 0 {
                    100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted as f64
                } else {
                    0.0
                };
                format!(" mtp={avg_tok:.2}tok/rnd({acc_pct:.1}%)")
            } else {
                String::new()
            };
            eprintln!(
                "[{:03}] id={} prompt={} gen={} ({stop_reason}) prefill={prefill_ms:.1}ms ({prefill_tok_s:.1} tok/s) decode={decode_tok_s:.2} tok/s{mtp_note}",
                idx + 1,
                row.id,
                prompt_ids.len(),
                gen_ids.len(),
            );
            let record = BatchOutputRow {
                id: row.id,
                prompt_tokens: prompt_ids.len(),
                generated_tokens: gen_ids.len(),
                prefill_ms,
                prefill_tok_s,
                decode_ms,
                decode_tok_s,
                stop_reason: stop_reason.to_owned(),
                text,
            };
            let line = serde_json::to_string(&record)?;
            if let Some(w) = out_writer.as_mut() {
                writeln!(w, "{line}")?;
                w.flush()?;
            } else {
                println!("{line}");
            }
        }
        return Ok(());
    }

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
            .collect::<Result<_, _>>()?
    } else {
        let user_text = args
            .prompt
            .as_deref()
            .unwrap_or("What is 2 + 2? Answer concisely.");
        if is_eval_ppl && args.reasoning_effort == "none" && args.system.is_none() {
            let mut ids = vec![1u32];
            ids.extend(tok.encode_text(user_text));
            ids
        } else {
            tok.encode_chat(args.system.as_deref(), user_text, default_effort)
        }
    };

    let capacity = args
        .capacity
        .unwrap_or_else(|| (prompt_ids.len() + args.steps + 128).max(4096));
    println!("Model: {}", cfg.summary_line());
    let mut model = Mistral5MetalModel::load_with_options(
        &args.model_dir,
        capacity,
        DEFAULT_PREFILL_CHUNK,
        dense_precision,
        kv_precision,
        moe_precision,
    )?;
    let mtp_draft_steps = if mtp_enabled {
        args.mtp_steps.unwrap_or_else(|| model.mtp_depth())
    } else {
        0
    };
    println!(
        "Device: {} | Dense: {:?} | KV: {:?} | MoE: {:?} | MTP: {} | Weights: {:.2} GiB | Prompt: {} tok | Steps: {} | Capacity: {capacity}",
        model.device_name(),
        model.dense_precision(),
        model.kv_precision(),
        model.moe_precision(),
        mtp_draft_steps,
        model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        prompt_ids.len(),
        args.steps,
    );

    if args.eval_ppl || args.save_ref_logprobs.is_some() || args.compare_ref_logprobs.is_some() {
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
    let prefill_ms = stats.prefill_ms;
    let decode_ms = stats.decode_ms;
    let stop_reason = stats.stop_reason;
    let decode_steps = gen_ids.len().saturating_sub(1);
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_ids.len() as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
        decode_steps as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let text = tok.decode(&gen_ids, true);

    println!(
        "Prefill: {} tokens in {prefill_ms:.2} ms ({prefill_tok_s:.1} tok/s)",
        prompt_ids.len()
    );
    println!(
        "Decode:  {decode_steps} tokens in {decode_ms:.2} ms ({decode_tok_s:.2} tok/s, stop={stop_reason})"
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
            let first_diff = gen_ids.iter().zip(&plain.tokens).position(|(a, b)| a != b);
            bail!(
                "MTP greedy parity mismatch at index {first_diff:?} (mtp len={}, plain len={})",
                gen_ids.len(),
                plain.tokens.len()
            );
        }
    }
    println!(
        "Generated IDs ({}): {:?}",
        gen_ids.len(),
        &gen_ids[..gen_ids.len().min(32)]
    );
    println!("--- Output ---\n{text}\n--------------");

    if let Some(path) = &args.json_out {
        let summary = serde_json::json!({
            "model": cfg.summary_line(),
            "device": model.device_name(),
            "prompt_tokens": prompt_ids.len(),
            "generated_tokens": gen_ids.len(),
            "prefill_ms": prefill_ms,
            "prefill_tok_s": prefill_tok_s,
            "decode_ms": decode_ms,
            "decode_tok_s": decode_tok_s,
            "stop_reason": stop_reason,
            "generated_ids": gen_ids,
            "text": text,
        });
        fs::write(path, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}
