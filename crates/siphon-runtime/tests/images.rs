//! Image rows in prefill (`Model::prefill_with_images`) and in the prefix cache's keys.
//!
//! An image's rows replace the normed embeddings of its placeholder tokens. These tests
//! stand text in for an image: the image's rows are the normed embeddings of some tokens
//! (`Model::embedding_rows`), so a prompt with placeholders and those rows must match the
//! prompt with the tokens closely (and match exactly when chunked identically), wherever
//! the chunks cut the image.
//!
//! Needs the checkpoint and about 20 GB of GPU memory, so every test is ignored:
//!
//! ```sh
//! SIPHON_MODEL=<model-dir> cargo test --release -p siphon-runtime --test images -- \
//!     --ignored --nocapture --test-threads 1
//! ```
//!
//! The prompts are slices of the tokens of `reference/out/anyhow-chunked.safetensors` (or
//! `SIPHON_CAPTURE`).

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::{env, fs, ops::Range, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context as _, ensure};
use safetensors::{Dtype, SafeTensors};
use siphon::{Checkpoint, TextConfig, prefix_hash::prefix_boundary};
use siphon_runtime::{
    Gpu,
    draft::DraftOptions,
    model::{DEFAULT_PREFILL_CHUNK, ImageRows, Model, PrefillLogits},
    ops::attention::KvFormat,
    spec::{DraftSource, Drafts, Prompt, Speculator, Width, load_draft},
    weights::{WeightFormat, Weights},
};

const CAPACITY: usize = 8192;
const CHUNK: usize = DEFAULT_PREFILL_CHUNK;
const STEPS: usize = 48;
/// The image placeholder, `<|unused_200054|>`.
const PLACEHOLDER: u32 = 200_054;
/// The prompt's length: its last chunk boundary is 4,096.
const PROMPT: usize = 5000;
/// Image runs: one across the chunk boundary at 2,048, one of a single placeholder, and
/// one across the boundary at 4,096.
const RUNS: [Range<usize>; 3] = [1900..2300, 3000..3001, 4090..4100];

fn capture_tokens() -> anyhow::Result<Vec<u32>> {
    let path = env::var_os("SIPHON_CAPTURE").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../reference/out/anyhow-chunked.safetensors")
        },
        PathBuf::from,
    );
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let capture = SafeTensors::deserialize(&bytes)?;
    let view = capture.tensor("tokens")?;
    ensure!(view.dtype() == Dtype::I32, "tokens are {:?}", view.dtype());
    view.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| Ok(u32::try_from(i32::from_le_bytes(*b))?))
        .collect()
}

/// Maximum allowed KL(uncut || cached) when a prefix cache hit changes prefill chunk
/// boundaries (`prompt_len - 1` vs multiples of 2,048). Broken image/cache restores diverge
/// by orders of magnitude (`KL > 0.1`).
const MAX_CACHE_KL: f64 = 1e-3;
/// Minimum KL divergence required for negative controls (different image rows hundreds of
/// tokens earlier in the prompt typically shift final-token KL by ~1e-2..1e-1, well above
/// `MAX_CACHE_KL`).
const MIN_NEG_CONTROL_KL: f64 = 5e-3;

/// KL(want || got) over softmax of the logits.
fn kl(want: &[f32], got: &[f32]) -> f64 {
    let log_softmax = |x: &[f32]| {
        let max = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let sum: f64 = x.iter().map(|&v| f64::from(v - max).exp()).sum();
        let log_sum = sum.ln();
        x.iter()
            .map(|&v| f64::from(v - max) - log_sum)
            .collect::<Vec<_>>()
    };
    let (p, q) = (log_softmax(want), log_softmax(got));
    p.iter().zip(&q).map(|(lp, lq)| lp.exp() * (lp - lq)).sum()
}

fn load() -> anyhow::Result<(Gpu, Model, Speculator)> {
    let model_dir = PathBuf::from(env::var_os("SIPHON_MODEL").context("set SIPHON_MODEL")?);
    let gpu = Gpu::new(0)?;
    let config = TextConfig::load(&model_dir)?;
    let passes = config.loop_config.num_passes;
    let checkpoint = Checkpoint::open(&model_dir)?;
    let weights = Weights::load(&checkpoint, &config, gpu.stream())?;
    let mut model = Model::with_formats(
        &gpu,
        config,
        weights,
        passes,
        CAPACITY,
        KvFormat::Fp8,
        WeightFormat::Fp8,
    )?;
    model.add_slots(1)?;
    let draft = load_draft(
        &mut model,
        &checkpoint,
        DraftSource::Bundled,
        CAPACITY,
        &DraftOptions::fast(),
    )?;
    let spec = Speculator::with_draft(&model, draft, Width::Fixed(7))?;
    Ok((gpu, model, spec))
}

/// A prompt with images: its placeholder tokens, the rows of each image, and the same
/// prompt with each image's stand-in tokens, whose prefill it must equal.
struct ImagePrompt {
    tokens: Vec<u32>,
    text: Vec<u32>,
    images: Vec<ImageRows>,
}

impl ImagePrompt {
    /// `base` with the runs of `RUNS` as images that stand in for `stand_in[run]`.
    fn new(model: &Model, base: &[u32], stand_in: &[u32]) -> anyhow::Result<Self> {
        let mut tokens = base.to_vec();
        let mut text = base.to_vec();
        let mut images = Vec::new();
        for run in RUNS {
            tokens[run.clone()].fill(PLACEHOLDER);
            text[run.clone()].copy_from_slice(&stand_in[run.clone()]);
            images.push(ImageRows {
                position: run.start,
                rows: Arc::new(model.embedding_rows(&stand_in[run.clone()])?),
            });
        }
        Ok(Self {
            tokens,
            text,
            images,
        })
    }

    /// The images overlapping `start..end`, and a note of the chunk asked for.
    fn source(&self, asked: &mut Vec<(usize, usize)>, start: usize, end: usize) -> Vec<ImageRows> {
        asked.push((start, end));
        self.images
            .iter()
            .zip(RUNS)
            .filter(|(_, run)| run.start < end && run.end > start)
            .map(|(image, _)| image.clone())
            .collect()
    }

    /// The prompt's cache key: the tokens with each image's placeholders replaced by ids
    /// above every token, from `seed`.
    fn key(&self, seed: u32) -> Vec<u32> {
        let mut key = self.tokens.clone();
        for run in RUNS {
            for (k, id) in key[run].iter_mut().enumerate() {
                *id = 0x8000_0000 | (seed.wrapping_mul(0x9e37_79b9) ^ k as u32);
            }
        }
        key
    }
}

#[derive(Debug)]
struct Run {
    logits: Vec<f32>,
    tokens: Vec<u32>,
    rounds: usize,
    accepted_at: Vec<usize>,
}

fn generate(model: &mut Model, spec: &mut Speculator, first: u32) -> anyhow::Result<Run> {
    let logits = model.logits()?;
    let mut tokens = vec![first];
    tokens.extend(spec.generate(model, STEPS, Drafts::Dspark)?);
    tokens.truncate(STEPS + 1);
    let stats = spec.stats();
    Ok(Run {
        logits,
        tokens,
        rounds: stats.rounds,
        accepted_at: stats.accepted_at.clone(),
    })
}

fn check_run_parity(name: &str, got: &Run, want: &Run) -> anyhow::Result<()> {
    ensure!(
        got.logits.iter().all(|v| v.is_finite()),
        "{name}: non-finite logits"
    );
    let div = kl(&want.logits, &got.logits);
    let max_abs = want
        .logits
        .iter()
        .zip(&got.logits)
        .map(|(w, g)| (w - g).abs())
        .fold(0.0f32, f32::max);
    println!(
        "{name}: first {} vs {}, KL {div:.2e}, max_abs {max_abs:.2e}, rounds {} vs {}",
        got.tokens[0], want.tokens[0], got.rounds, want.rounds
    );
    ensure!(
        div <= MAX_CACHE_KL,
        "{name}: KL {div:.2e} exceeds {MAX_CACHE_KL:.2e} (max_abs {max_abs:.2e})"
    );
    ensure!(
        got.tokens[0] == want.tokens[0],
        "{name}: first token {} != {}",
        got.tokens[0],
        want.tokens[0]
    );
    ensure!(
        got.tokens.len() == want.tokens.len() && got.rounds > 0,
        "{name}: invalid generation ({} tokens, {} rounds)",
        got.tokens.len(),
        got.rounds
    );
    if want.accepted_at.iter().sum::<usize>() > 0 {
        ensure!(
            got.accepted_at.iter().sum::<usize>() > 0,
            "{name}: speculation accepted 0 drafts"
        );
    }
    Ok(())
}

/// Speculates after a prefill of `text` from position 0.
fn text_run(model: &mut Model, spec: &mut Speculator, text: &[u32]) -> anyhow::Result<Run> {
    model.reset()?;
    let first = spec.prefill(model, text, CHUNK)?;
    generate(model, spec, first)
}

/// Speculates after `prompt` with `key` through the prefix cache; returns the run and the
/// tokens that came from the cache.
fn cached_run(
    model: &mut Model,
    spec: &mut Speculator,
    prompt: &ImagePrompt,
    key: &[u32],
) -> anyhow::Result<(Run, usize)> {
    let mut asked = Vec::new();
    let mut source = |start: usize, end: usize| Ok(prompt.source(&mut asked, start, end));
    let (first, cached) = spec.prefill_cached(
        model,
        Prompt {
            tokens: &prompt.tokens,
            key,
            images: Some(&mut source),
        },
        CHUNK,
    )?;
    Ok((generate(model, spec, first)?, cached))
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn image_rows_stand_in_for_text() -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load()?;
    let capture = capture_tokens()?;
    ensure!(capture.len() >= 2 * PROMPT, "the capture is too short");
    let base = &capture[..PROMPT];
    let prompt = ImagePrompt::new(&model, base, &capture[PROMPT..2 * PROMPT])?;

    // The model alone: whole, and resumed at the chunk boundary inside the first image.
    model.reset()?;
    let want = model.prefill(&prompt.text, CHUNK, PrefillLogits::Last)?;
    let want_logits = model.logits()?;
    for split in [None, Some(CHUNK)] {
        model.reset()?;
        let mut asked = Vec::new();
        let mut source = |start: usize, end: usize| Ok(prompt.source(&mut asked, start, end));
        let pieces: Vec<&[u32]> = match split {
            None => vec![&prompt.tokens[..]],
            Some(at) => vec![&prompt.tokens[..at], &prompt.tokens[at..]],
        };
        let mut got = 0;
        for piece in pieces {
            got =
                model.prefill_with_images(piece, CHUNK, PrefillLogits::Last, None, &mut source)?;
        }
        let logits = model.logits()?;
        let div = kl(&want_logits, &logits);
        println!("split at {split:?}: chunks asked {asked:?}, KL {div:.2e}");
        ensure!(
            asked == [(0, 2048), (2048, 4096), (4096, PROMPT)],
            "prefill asked for {asked:?}"
        );
        ensure!(
            got == want && div <= MAX_CACHE_KL,
            "split at {split:?}: token {got} vs {want}, KL {div:.2e}"
        );
    }

    // Negative control: other rows for the first image change the logits.
    let other = ImagePrompt::new(&model, base, &capture[1000..1000 + PROMPT])?;
    model.reset()?;
    let mut asked = Vec::new();
    let mut source = |start: usize, end: usize| Ok(other.source(&mut asked, start, end));
    model.prefill_with_images(
        &prompt.tokens,
        CHUNK,
        PrefillLogits::Last,
        None,
        &mut source,
    )?;
    let neg_kl = kl(&want_logits, &model.logits()?);
    ensure!(
        neg_kl >= MIN_NEG_CONTROL_KL,
        "other image rows left the logits too close (KL {neg_kl:.2e})"
    );

    // With the draft: the taps at image positions come from the image rows, so speculation
    // matches the text prompt's logits and first token closely.
    let want_run = text_run(&mut model, &mut spec, &prompt.text)?;
    model.reset()?;
    let (got_run, cached) = cached_run(&mut model, &mut spec, &prompt, &prompt.key(1))?;
    ensure!(cached == 0, "{cached} tokens came from a disabled cache");
    check_run_parity("speculation with image rows", &got_run, &want_run)?;
    Ok(())
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prompts_that_differ_only_in_an_image_do_not_share_an_entry() -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load()?;
    let capture = capture_tokens()?;
    ensure!(capture.len() >= 2 * PROMPT, "the capture is too short");
    let base = &capture[..PROMPT];
    let x = ImagePrompt::new(&model, base, &capture[PROMPT..2 * PROMPT])?;
    let y = ImagePrompt::new(&model, base, &capture[3000..3000 + PROMPT])?;
    ensure!(
        x.tokens == y.tokens,
        "the prompts differ in more than their images"
    );
    let (key_x, key_y) = (x.key(1), x.key(2));
    let want_x = text_run(&mut model, &mut spec, &x.text)?;
    let want_y = text_run(&mut model, &mut spec, &y.text)?;
    ensure!(
        kl(&want_x.logits, &want_y.logits) >= MIN_NEG_CONTROL_KL,
        "the stand-in texts give nearly identical logits"
    );

    let boundary = prefix_boundary(PROMPT);
    spec.enable_prefix_cache(&model, 1, Duration::from_secs(600))?;
    let steps = [
        ("x, cold", &x, &key_x, 0, &want_x),
        ("x again", &x, &key_x, boundary, &want_x),
        ("y, same tokens, other image", &y, &key_y, 0, &want_y),
        ("y again", &y, &key_y, boundary, &want_y),
        ("x after y", &x, &key_x, 0, &want_x),
    ];
    for (name, prompt, key, want_cached, want) in steps {
        let (got, cached) = cached_run(&mut model, &mut spec, prompt, key)?;
        ensure!(
            cached == want_cached,
            "{name}: {cached} tokens came from the cache, expected {want_cached}"
        );
        check_run_parity(name, &got, want)?;
    }

    // Negative control: y under x's key takes x's entry, and with it x's image.
    let (got, cached) = cached_run(&mut model, &mut spec, &y, &key_x)?;
    let wrong_kl = kl(&want_y.logits, &got.logits);
    println!("y under x's key: {cached} cached, KL vs y {wrong_kl:.2e}");
    ensure!(
        cached == boundary && wrong_kl >= MIN_NEG_CONTROL_KL,
        "y under x's key should hit x's entry ({boundary}) and diverge from y (got cached={cached}, KL={wrong_kl:.2e})"
    );
    Ok(())
}
