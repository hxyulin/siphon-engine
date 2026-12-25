//! Checks on a real checkpoint that batched steps keep every slot's `DFlash-2` context complete.

use std::path::PathBuf;

use anyhow::{Context as _, Result};
use siphon::SamplingParams;

#[cfg(target_os = "linux")]
use super::cuda::GenericCudaDecoderModel as Model;
#[cfg(target_os = "macos")]
use super::metal::GenericMetalDecoderModel as Model;
use super::{
    DecoderBackend as _, DecoderKvMode, DecoderLoadOptions, dflash_slots::DFLASH_BACKLOG_ROWS,
};
use crate::host_sampling::sample_logits_host;

/// `def merge_intervals(...)` with its docstring, as Muse Glimmer 1.5 tokens.
const PROMPT: [u32; 30] = [
    200_000, 1251, 20694, 18096, 35241, 77888, 35241, 38, 1750, 33895, 7055, 41504, 24, 873, 83788,
    2572, 1750, 33895, 7055, 41504, 24, 873, 145_983, 277, 10938, 48922, 63490, 1232, 24220, 34807,
];

/// Prefills `context` into `slot`, replacing what it held.
fn fill(model: &mut Model, slot: usize, context: &[u32]) -> Result<()> {
    model.reset_slot(slot);
    model.prefill_slot_cached_internal(slot, context, context, &[], &[])?;
    Ok(())
}

/// How many tokens drafted for `slot` after `text[..at]` continue `text`.
fn accepted(model: &mut Model, slot: usize, text: &[u32], at: usize) -> Result<usize> {
    let mut rng = 1;
    let draft = model
        .backend
        .draft_dflash_block(slot, text[at], 0.0, &mut rng)?;
    Ok(draft
        .draft_tokens
        .iter()
        .zip(&text[at + 1..])
        .take_while(|(a, b)| a == b)
        .count())
}

/// Feeds one text through batched steps in two slots and through prefills in a third. The drafter
/// must get as many tokens right after either. The negative control is a context that lost the
/// batched steps: the target still corrects its drafts, so only this comparison shows the loss.
#[test]
#[ignore = "requires a GPU, SIPHON_MODEL (Muse Glimmer 1.5 NVFP4) and SIPHON_DFLASH"]
fn drafts_after_batched_steps_are_as_good_as_after_a_prefill() -> Result<()> {
    const START: usize = 40;
    const STEPS: usize = 480;
    const REFERENCE: usize = 2;
    // Longer than one full backlog, and shorter than one.
    const DRAFT_EVERY: [usize; 2] = [DFLASH_BACKLOG_ROWS + 16, 40];

    let model_dir = PathBuf::from(std::env::var("SIPHON_MODEL").context("set SIPHON_MODEL")?);
    let dflash_dir = PathBuf::from(std::env::var("SIPHON_DFLASH").context("set SIPHON_DFLASH")?);
    let mut model = Model::load_with_options(
        &model_dir,
        DecoderLoadOptions {
            capacity: 8192,
            max_batch: 3,
            kv_mode: DecoderKvMode::Nvfp4,
            dflash_dir: Some(&dflash_dir),
            device_ordinal: 0,
            stage: None,
            lora_dir: None,
            lora_scale: 1.0,
            ..DecoderLoadOptions::default()
        },
    )?;
    let greedy = SamplingParams::GREEDY;

    let mut text = PROMPT.to_vec();
    let mut rng = 1;
    let logits = model.prefill(&PROMPT)?;
    text.push(sample_logits_host(&logits, &greedy, &mut rng));
    while text.len() < START + STEPS + 17 {
        let anchor = *text.last().expect("non-empty");
        text.extend(model.step_dflash2(anchor, &greedy, &mut rng)?.emitted);
    }
    let unrelated: Vec<u32> = (0..START + STEPS).map(|i| 1000 + i as u32 * 7).collect();

    for slot in [0, 1] {
        fill(&mut model, slot, &text[..START])?;
    }
    let (mut batched, mut prefilled, mut lost) = ([0; 2], [0; 2], [0; 2]);
    for step in 1..=STEPS {
        let at = START + step;
        let tok = text[at - 1];
        model.step_batch_tokens(&[0, 1], &[tok, tok], &[greedy, greedy])?;
        for slot in [0, 1] {
            if step % DRAFT_EVERY[slot] == 0 {
                batched[slot] += accepted(&mut model, slot, &text, at)?;

                fill(&mut model, REFERENCE, &text[..at])?;
                prefilled[slot] += accepted(&mut model, REFERENCE, &text, at)?;

                // The rings keep the unrelated rows where the batched steps should be. Metal defers
                // the last commit to the next draft, so draft once to write them.
                fill(&mut model, REFERENCE, &unrelated[..at])?;
                accepted(&mut model, REFERENCE, &text, at)?;
                fill(&mut model, REFERENCE, &text[..START])?;
                model.backend.set_dflash_ctx_len(REFERENCE, at);
                lost[slot] += accepted(&mut model, REFERENCE, &text, at)?;
            }
        }
    }
    eprintln!(
        "[dflash-overlap] accepted drafts per slot: {batched:?} after batched steps, {prefilled:?} after a prefill, {lost:?} without the steps"
    );
    for slot in [0, 1] {
        assert!(
            batched[slot] * 10 >= prefilled[slot] * 8,
            "slot {slot} lost drafter context"
        );
        assert!(
            lost[slot] * 2 < prefilled[slot],
            "the control for slot {slot} should draft worse"
        );
    }
    Ok(())
}
