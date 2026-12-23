//! Teacher-forced on-policy DSpark distillation dataset capture harness (`#[ignore]`).
//!
//! Runs a DeepSeek-V4.1 checkpoint (e.g. `deepseek-v41-flash-t16-102g-mac-s12`) in teacher-forced
//! prefill chunks over on-policy trajectories supplied in `SIPHON_TRAJ_JSON`, extracting:
//! - exact quantized target top-8 `(ids, logits)` at every decode position `t`,
//! - exact DSpark pre-`mtp.2.norm` BF16 hidden states `x_slots[5, hidden_size]` at every anchor,
//! - stock DSpark greedy drafts & confidence logits for apples-to-apples baseline verification.
//!
//! Usage (on Linux/CUDA host):
//! ```sh
//! SIPHON_MODEL=/home/hxyulin/models/deepseek-v41-flash-t16-102g-mac-s12 \
//! SIPHON_TRAJ_JSON=/tmp/dspark_trajs.json \
//! SIPHON_DSPARK_CAP_OUT=/tmp/dspark_cap.bin \
//! pixi run cargo test --release -p siphon-runtime --test dspark_distill_capture -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use siphon_runtime::{
    dsv41::{Dsv41CaptureOpts, Dsv41Config, Dsv41CudaDSpark, Dsv41CudaEngine, Dsv41CudaOptions},
    engram::resolve_engram_cache_bytes,
};

const TOPK_SAVE: usize = 8;
const BLOCK_K: usize = 5;
const PREFILL_CHUNK: usize = 64;

#[derive(Deserialize)]
struct TrajectoryEntry {
    split: String,
    prompt_len: usize,
    tokens: Vec<u32>,
}

fn extract_topk_f32(logits: &[f32]) -> ([u32; TOPK_SAVE], [f32; TOPK_SAVE]) {
    let mut top = [(f32::NEG_INFINITY, 0u32); TOPK_SAVE];
    let mut min_v = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v <= min_v {
            continue;
        }
        let tok = idx as u32;
        let mut ins = TOPK_SAVE - 1;
        while ins > 0 && v > top[ins - 1].0 {
            top[ins] = top[ins - 1];
            ins -= 1;
        }
        top[ins] = (v, tok);
        min_v = top[TOPK_SAVE - 1].0;
    }
    let mut ids = [0u32; TOPK_SAVE];
    let mut vals = [0.0f32; TOPK_SAVE];
    for i in 0..TOPK_SAVE {
        vals[i] = top[i].0;
        ids[i] = top[i].1;
    }
    (ids, vals)
}

#[test]
#[ignore = "requires SIPHON_MODEL, SIPHON_TRAJ_JSON, and SIPHON_DSPARK_CAP_OUT on a CUDA GPU"]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "end-to-end teacher-forced distillation dataset capture harness"
)]
fn capture_dspark_distill_dataset() {
    let model_dir = PathBuf::from(std::env::var("SIPHON_MODEL").expect("SIPHON_MODEL required"));
    let traj_path =
        PathBuf::from(std::env::var("SIPHON_TRAJ_JSON").expect("SIPHON_TRAJ_JSON required"));
    let out_path = PathBuf::from(
        std::env::var("SIPHON_DSPARK_CAP_OUT").expect("SIPHON_DSPARK_CAP_OUT required"),
    );

    let trajs: Vec<TrajectoryEntry> =
        serde_json::from_str(&std::fs::read_to_string(&traj_path).expect("read traj json"))
            .expect("parse traj json");
    assert!(!trajs.is_empty(), "need at least one trajectory");

    let t0 = Instant::now();
    let cfg_disk = Dsv41Config::from_dir(&model_dir).expect("load config.json");
    let engram_cache_bytes = resolve_engram_cache_bytes().expect("resolve engram cache");
    let mut cuda_opts = Dsv41CudaOptions::for_config(&cfg_disk);
    cuda_opts.kv_nvfp4 = true;
    let engine = Arc::new(
        Dsv41CudaEngine::load_dir_streaming_with_options(
            &model_dir,
            None,
            engram_cache_bytes,
            0,
            cuda_opts,
        )
        .expect("load Dsv41CudaEngine"),
    );
    let cfg = engine.config().clone();
    let d = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let tap_dim = cfg.dspark_target_layer_ids.len() * d;
    let mut state = engine.new_state().expect("new_state");
    let mut dspark = Dsv41CudaDSpark::new(&engine).expect("new DSpark");
    dspark.set_cuda_graph_enabled(true);

    eprintln!(
        "[capture] loaded model in {:.1}s (d={d}, vocab={vocab}, tap_dim={tap_dim}, trajs={})",
        t0.elapsed().as_secs_f64(),
        trajs.len()
    );

    let mut out = BufWriter::new(File::create(&out_path).expect("create capture file"));
    // Header: magic (8B) | hidden_size (u32) | block_k (u32) | topk (u32) | vocab (u32)
    out.write_all(b"DSPKCAP1").unwrap();
    out.write_all(&(d as u32).to_le_bytes()).unwrap();
    out.write_all(&(BLOCK_K as u32).to_le_bytes()).unwrap();
    out.write_all(&(TOPK_SAVE as u32).to_le_bytes()).unwrap();
    out.write_all(&(vocab as u32).to_le_bytes()).unwrap();

    let cap_opts = Dsv41CaptureOpts {
        full_logits: true,
        capture_dspark_hidden: true,
        ..Dsv41CaptureOpts::default()
    };

    let mut total_samples = 0usize;
    let mut stock_slot_hits = [0usize; BLOCK_K];
    let mut stock_prefix_sum = 0usize;
    let mut rng = 42u64;

    for (ti, traj) in trajs.iter().enumerate() {
        let seq = &traj.tokens;
        if seq.len() <= traj.prompt_len + BLOCK_K + 1 {
            continue;
        }
        let is_val: u32 = u32::from(traj.split == "val");
        state.reset().expect("reset state");
        dspark.reset().expect("reset dspark");

        // 1. Run target in prefill chunks, collecting exact target top-8 (ids, logits) & GPU taps.
        let mut topk_ids_all: Vec<[u32; TOPK_SAVE]> = Vec::with_capacity(seq.len());
        let mut topk_vals_all: Vec<[f32; TOPK_SAVE]> = Vec::with_capacity(seq.len());
        let mut taps_host: Vec<u16> = Vec::with_capacity(seq.len() * tap_dim);

        let mut pos = 0usize;
        while pos < seq.len() {
            let end = (pos + PREFILL_CHUNK).min(seq.len());
            let chunk = &seq[pos..end];
            let res = engine
                .forward_tokens_cuda(&mut state, chunk, pos, &cap_opts)
                .expect("target prefill chunk");
            let logits = res.logits.as_ref().expect("full_logits");
            for r in 0..chunk.len() {
                let (ids, vals) = extract_topk_f32(&logits[r * vocab..(r + 1) * vocab]);
                topk_ids_all.push(ids);
                topk_vals_all.push(vals);
            }
            let chunk_taps = engine
                .gpu()
                .stream()
                .clone_dtoh(&state.dspark_taps_gpu().slice(0..chunk.len() * tap_dim))
                .expect("dtoh taps");
            taps_host.extend_from_slice(&chunk_taps);
            pos = end;
        }

        // 2. Seed DSpark SWA ring with prompt[0..prompt_len], then step anchor_pos = prompt_len..
        let p_len = traj.prompt_len.max(1);
        let prompt_taps_gpu = engine
            .gpu()
            .stream()
            .clone_htod(&taps_host[..p_len * tap_dim])
            .expect("htod prompt taps");
        dspark
            .seed_prefill_gpu(&engine, &prompt_taps_gpu, p_len)
            .expect("seed_prefill_gpu");

        let mut single_tap_gpu = engine
            .gpu()
            .stream()
            .alloc_zeros::<u16>(tap_dim)
            .expect("alloc single tap");
        let last_anchor = seq.len() - BLOCK_K - 1;
        for anchor_pos in p_len..=last_anchor {
            let last_pos = anchor_pos - 1;
            let tap_slice = &taps_host[last_pos * tap_dim..(last_pos + 1) * tap_dim];
            engine
                .gpu()
                .stream()
                .memcpy_htod(tap_slice, &mut single_tap_gpu)
                .expect("htod tap");
            let anchor_tok = seq[anchor_pos];
            let d_out = dspark
                .draft_block_gpu_with_len(
                    &engine,
                    anchor_tok,
                    &single_tap_gpu,
                    last_pos,
                    BLOCK_K,
                    0.0,
                    None,
                    &mut rng,
                )
                .expect("draft_block");
            let x_slots = dspark
                .copy_last_x_slots_bf16(BLOCK_K, d)
                .expect("copy_last_x_slots_bf16");

            // Track stock DSpark agreement vs exact s12 target argmax (topk_ids_all[anchor_pos + s][0]).
            let mut prefix_ok = true;
            let mut accepted = 0usize;
            for s in 0..BLOCK_K {
                let tgt = topk_ids_all[anchor_pos + s][0];
                if d_out.tokens[s] == tgt {
                    stock_slot_hits[s] += 1;
                    if prefix_ok {
                        accepted += 1;
                    }
                } else {
                    prefix_ok = false;
                }
            }
            stock_prefix_sum += 1 + accepted;
            total_samples += 1;

            // Record layout:
            // is_val(u32) | anchor_tok(u32) | stock_toks[5](u32) | stock_conf[5](f32)
            // | target_top8_ids[5*8](u32) | target_top8_logits[5*8](f32) | x_slots_bf16[5*d](u16)
            out.write_all(&is_val.to_le_bytes()).unwrap();
            out.write_all(&anchor_tok.to_le_bytes()).unwrap();
            for &tok in d_out.tokens.iter().take(BLOCK_K) {
                out.write_all(&tok.to_le_bytes()).unwrap();
            }
            for &conf in d_out.confidence.iter().take(BLOCK_K) {
                out.write_all(&conf.to_le_bytes()).unwrap();
            }
            for row in &topk_ids_all[anchor_pos..anchor_pos + BLOCK_K] {
                for &id in row {
                    out.write_all(&id.to_le_bytes()).unwrap();
                }
            }
            for row in &topk_vals_all[anchor_pos..anchor_pos + BLOCK_K] {
                for &val in row {
                    out.write_all(&val.to_le_bytes()).unwrap();
                }
            }
            for &bits in &x_slots {
                out.write_all(&bits.to_le_bytes()).unwrap();
            }

            // Advance DSpark SWA ring with `tap[anchor_pos]` for the next anchor position!
            let cur_tap_slice = &taps_host[anchor_pos * tap_dim..(anchor_pos + 1) * tap_dim];
            engine
                .gpu()
                .stream()
                .memcpy_htod(cur_tap_slice, &mut single_tap_gpu)
                .expect("htod cur tap");
            dspark
                .commit_accepted_gpu(&engine, &single_tap_gpu, 1, anchor_pos)
                .expect("commit_accepted_gpu");
        }

        if (ti + 1) % 5 == 0 || ti + 1 == trajs.len() {
            let e_tok = stock_prefix_sum as f64 / total_samples.max(1) as f64;
            let rates: Vec<String> = stock_slot_hits
                .iter()
                .map(|&h| format!("{:.1}%", 100.0 * h as f64 / total_samples.max(1) as f64))
                .collect();
            eprintln!(
                "[capture] traj {}/{}: samples={} stock E[tok/rnd]={:.3} slot_acc=[{}]",
                ti + 1,
                trajs.len(),
                total_samples,
                e_tok,
                rates.join(", ")
            );
        }
    }
    out.flush().unwrap();
    eprintln!(
        "[capture] DONE: {} samples written to {} in {:.1}s",
        total_samples,
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
}
