//! Speculative greedy parity and heterogeneous batch parity verifiers for generic decoders,
//! with BF16 1-ULP near-tie tolerance and decoded diff diagnostics.

use anyhow::{Result, bail, ensure};
use siphon::{BatchModel, SamplingParams};
use siphon_runtime::{
    decoder_engine::{DecoderBackend, GenericDecoderEngine},
    host_sampling::sample_logits_host,
};

use crate::serve::chat::Vocab;

use super::Args;

/// Computes the 1-ULP spacing of BF16 (7 mantissa bits) at magnitude `max_abs_logit`:
/// `2^(floor(log2(v)) - 7)` for `v >= 1.0`, floored at `1e-3`.
#[must_use]
pub(super) fn bf16_ulp(max_abs_logit: f32) -> f32 {
    let v = max_abs_logit.abs();
    if !v.is_finite() || v < 1.0 {
        return 1e-3;
    }
    let exp = v.log2().floor() as i32;
    2.0_f32.powi(exp - 7).max(1e-3)
}

/// Parity tolerance combining the base `5e-2` margin with 1 BF16 ULP at `max_abs_logit`.
#[must_use]
pub(super) fn bf16_parity_tolerance(max_abs_logit: f32) -> f32 {
    (5e-2_f32).max(bf16_ulp(max_abs_logit))
}

fn format_tok_label(vocab: Option<&Vocab>, id: u32) -> String {
    match vocab {
        Some(v) => {
            let piece = v.decode(&[id]);
            format!("{id} ({piece:?})")
        }
        None => id.to_string(),
    }
}

fn format_token_window_preview(vocab: Option<&Vocab>, toks: &[u32], start: usize) -> String {
    let end = (start + 32).min(toks.len());
    let slice = &toks[start..end];
    match vocab {
        Some(v) => {
            let decoded = v.decode(slice);
            format!("[{start}..{end}] {decoded:?}")
        }
        None => format!("[{start}..{end}] {slice:?}"),
    }
}

struct ParityDiffInfo {
    index: usize,
    plain_id: u32,
    spec_id: u32,
    plain_logit: f32,
    spec_logit: f32,
    gap: f32,
    ulp: f32,
    tol: f32,
}

/// Runs heterogeneous-prompt multi-slot batch parity against solo greedy generation.
pub(super) fn run_batch_parity_check<B: DecoderBackend>(
    model: &mut GenericDecoderEngine<B>,
    prompt_ids: &[u32],
    batch: usize,
    steps: usize,
    greedy_sampling: SamplingParams,
) -> Result<()> {
    let parity_steps = steps.min(32);
    let slots: Vec<usize> = (0..batch).collect();
    let mut ref_prompts: Vec<Vec<u32>> = Vec::with_capacity(batch);
    for s in 0..batch {
        let keep = prompt_ids.len().saturating_sub(s * 3).max(8);
        ref_prompts.push(prompt_ids[..keep].to_vec());
    }
    let mut ref_seqs: Vec<Vec<u32>> = Vec::with_capacity(batch);
    for p in &ref_prompts {
        model.reset();
        let mut seq = Vec::with_capacity(parity_steps);
        let first = model.prefill_slot(0, p, greedy_sampling)?;
        seq.push(first);
        let mut cur = first;
        for _ in 1..parity_steps {
            cur = model.step_greedy(cur)?;
            seq.push(cur);
        }
        model.release_slot(0);
        ref_seqs.push(seq);
    }

    let mut cur_toks = Vec::with_capacity(batch);
    let mut got_seqs: Vec<Vec<u32>> = vec![Vec::with_capacity(parity_steps); batch];
    for (s, p) in ref_prompts.iter().enumerate() {
        let first = model.prefill_slot(s, p, greedy_sampling)?;
        got_seqs[s].push(first);
        cur_toks.push(first);
    }
    let greedy_vec = vec![greedy_sampling; batch];
    for _ in 1..parity_steps {
        cur_toks = model.step_batch(&slots, &cur_toks, &greedy_vec)?;
        for (s, &t) in cur_toks.iter().enumerate() {
            got_seqs[s].push(t);
        }
    }
    for s in 0..batch {
        model.release_slot(s);
        ensure!(
            got_seqs[s] == ref_seqs[s],
            "`{}` batch parity mismatch on slot {s}/{batch}:\n  got={:?}\n  ref={:?}",
            model.arch_spec().arch_name,
            got_seqs[s],
            ref_seqs[s]
        );
    }
    println!(
        "Batch parity PASS: B={batch} x {parity_steps} steps (heterogeneous prompts) 100% bit-exact"
    );
    Ok(())
}

/// Verifies greedy speculative decoding (`DFly2.1` or `DFlash-2`) against plain autoregressive
/// greedy generation with BF16 1-ULP near-tie tolerance and decoded diff diagnostics.
#[expect(
    clippy::too_many_lines,
    reason = "runs plain vs speculative greedy capture, target-logit margin probe, and diff diagnostics"
)]
pub(super) fn run_spec_parity_check<B: DecoderBackend>(
    args: &Args,
    vocab: Option<&Vocab>,
    prompt_ids: &[u32],
    greedy_sampling: SamplingParams,
    model: &mut GenericDecoderEngine<B>,
) -> Result<()> {
    let parity_steps = args.steps.min(64);
    let mut rng_a = args.seed;
    let mut plain_toks = Vec::with_capacity(parity_steps);
    let first_logits = model.prefill(prompt_ids)?;
    let mut next = sample_logits_host(&first_logits, &greedy_sampling, &mut rng_a);
    plain_toks.push(next);
    for _ in 1..parity_steps {
        next = model.step_greedy(next)?;
        plain_toks.push(next);
    }

    model.reset();
    let mut rng_b = args.seed;
    let mut spec_toks = Vec::with_capacity(parity_steps);
    let first_logits_s = model.prefill(prompt_ids)?;
    let mut anchor = sample_logits_host(&first_logits_s, &greedy_sampling, &mut rng_b);
    spec_toks.push(anchor);
    let (mut total_acc, mut total_prop, mut parity_rounds) = (0usize, 0usize, 0usize);
    while spec_toks.len() < parity_steps {
        let res = if model.has_dfly2() {
            model.step_dfly2_greedy(anchor)?.0
        } else {
            model.step_dflash2(anchor, &greedy_sampling, &mut rng_b)?
        };
        parity_rounds += 1;
        total_acc += res.accepted_drafts;
        total_prop += res.proposed_drafts;
        for &t in &res.emitted {
            if spec_toks.len() < parity_steps {
                spec_toks.push(t);
            }
            anchor = t;
        }
    }

    let matches = plain_toks
        .iter()
        .zip(&spec_toks)
        .filter(|(a, b)| a == b)
        .count();
    let first_diff = plain_toks.iter().zip(&spec_toks).position(|(a, b)| a != b);

    let mut diff_info: Option<ParityDiffInfo> = None;
    if let Some(di) = first_diff {
        // Measure exact target logit margin between plain and speculative tokens at `first_diff`
        // so 1-ULP BF16 rounding flips are immediately distinguishable from true divergences.
        let diff_logits = if di == 0 {
            first_logits
        } else {
            model.reset();
            let _ = model.prefill(prompt_ids)?;
            for &t in &plain_toks[..di - 1] {
                let _ = model.step_greedy(t)?;
            }
            model.step(plain_toks[di - 1])?
        };
        let p_id = plain_toks[di];
        let s_id = spec_toks[di];
        let p_idx = p_id as usize;
        let s_idx = s_id as usize;
        if p_idx < diff_logits.len() && s_idx < diff_logits.len() {
            let plain_logit = diff_logits[p_idx];
            let spec_logit = diff_logits[s_idx];
            let max_abs_logit = plain_logit.abs().max(spec_logit.abs());
            let gap = (plain_logit - spec_logit).abs();
            let ulp = bf16_ulp(max_abs_logit);
            let tol = bf16_parity_tolerance(max_abs_logit);
            diff_info = Some(ParityDiffInfo {
                index: di,
                plain_id: p_id,
                spec_id: s_id,
                plain_logit,
                spec_logit,
                gap,
                ulp,
                tol,
            });
        }
    }

    let spec_label = if model.has_dfly2() {
        "DFly2.1"
    } else {
        "DFlash-2"
    };
    println!(
        "Parity ({spec_label} greedy, {} tok): {}/{} exact matches | first_diff={:?} (gap={:?}, bf16_ulp={:?}) | accept={}/{} ({:.2} tok/round)",
        parity_steps,
        matches,
        parity_steps,
        first_diff,
        diff_info.as_ref().map(|d| d.gap),
        diff_info.as_ref().map(|d| d.ulp),
        total_acc,
        total_prop,
        (spec_toks.len().saturating_sub(1)) as f64 / parity_rounds.max(1) as f64,
    );

    if let Some(ref d) = diff_info {
        println!(
            "  first_diff[{}]: plain_tok={} logit={:.4} | spec_tok={} logit={:.4} | gap={:.5} | bf16_ulp={:.5} (tol={:.5})",
            d.index,
            format_tok_label(vocab, d.plain_id),
            d.plain_logit,
            format_tok_label(vocab, d.spec_id),
            d.spec_logit,
            d.gap,
            d.ulp,
            d.tol,
        );
    }

    let passed = matches == parity_steps || diff_info.as_ref().is_some_and(|d| d.gap <= d.tol);
    if !passed {
        if let Some(di) = first_diff {
            let start = di.saturating_sub(4);
            println!(
                "  plain preview: {}",
                format_token_window_preview(vocab, &plain_toks, start)
            );
            println!(
                "  spec  preview: {}",
                format_token_window_preview(vocab, &spec_toks, start)
            );
        }
        bail!(
            "{spec_label} greedy parity mismatch ({matches}/{parity_steps}, first_diff={first_diff:?}, gap={:?}, tol={:?})",
            diff_info.as_ref().map(|d| d.gap),
            diff_info.as_ref().map(|d| d.tol),
        );
    }

    model.reset();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_ulp_and_tolerance_scale_with_logit_magnitude() {
        // Sub-unit and non-finite magnitudes floor at 1e-3.
        assert!((bf16_ulp(0.0) - 1e-3).abs() < 1e-7);
        assert!((bf16_ulp(0.5) - 1e-3).abs() < 1e-7);
        assert!((bf16_ulp(f32::NAN) - 1e-3).abs() < 1e-7);
        assert!((bf16_ulp(f32::INFINITY) - 1e-3).abs() < 1e-7);

        // Exact BF16 ULP: 2^(floor(log2(v)) - 7).
        assert!((bf16_ulp(1.0) - (1.0 / 128.0)).abs() < 1e-7);
        assert!((bf16_ulp(8.0) - 0.0625).abs() < 1e-7);
        assert!((bf16_ulp(16.0) - 0.125).abs() < 1e-7);
        assert!((bf16_ulp(31.9) - 0.125).abs() < 1e-7);
        assert!((bf16_ulp(-24.0) - 0.125).abs() < 1e-7);
        assert!((bf16_ulp(32.0) - 0.25).abs() < 1e-7);

        // Tolerance floors at 5e-2 and rises to bf16_ulp for large logits.
        assert!((bf16_parity_tolerance(2.0) - 5e-2).abs() < 1e-7);
        assert!((bf16_parity_tolerance(16.5) - 0.125).abs() < 1e-7);
        assert!((bf16_parity_tolerance(33.0) - 0.25).abs() < 1e-7);
    }

    #[test]
    fn preview_window_caps_at_32_tokens() {
        let toks: Vec<u32> = (0..50).collect();
        let preview = format_token_window_preview(None, &toks, 10);
        assert!(preview.starts_with("[10..42] "));
        assert!(preview.ends_with(", 41]"));
        assert!(!preview.contains(", 42]"));
    }
}
