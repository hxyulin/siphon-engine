//! Teacher-forcing FP64 perplexity evaluation for generic decoder benchmarks.

use std::time::Instant;

use anyhow::Result;
use siphon_runtime::decoder_engine::{DecoderBackend, GenericDecoderEngine};

/// Runs exact teacher-forcing NLL/perplexity evaluation across `prompt_ids`.
pub(super) fn run_generic_ppl_eval<B: DecoderBackend>(
    prompt_ids: &[u32],
    model: &mut GenericDecoderEngine<B>,
) -> Result<()> {
    let t0 = Instant::now();
    let all_logits = model.prefill_all_logits(prompt_ids)?;
    let v_size = model.arch_spec().vocab;
    let n_pos = prompt_ids.len().saturating_sub(1);
    let mut nll_sum = 0.0_f64;
    for p in 0..n_pos {
        let row = &all_logits[p * v_size..(p + 1) * v_size];
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max_l
            + row
                .iter()
                .map(|&x| f64::from(x - max_l).exp())
                .sum::<f64>()
                .ln() as f32;
        let target = prompt_ids[p + 1] as usize;
        nll_sum += f64::from(lse - row[target]);
    }
    let mean_nll = nll_sum / n_pos.max(1) as f64;
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "EvalPPL: {n_pos} positions in {dt:.2}s ({:.1} tok/s) | NLL={mean_nll:.5} | PPL={:.4}",
        n_pos as f64 / dt.max(1e-9),
        mean_nll.exp(),
    );
    Ok(())
}
