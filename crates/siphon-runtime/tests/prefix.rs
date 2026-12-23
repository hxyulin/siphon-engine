//! The prefix cache (`Speculator::prefill_cached`, `Speculator::claim_slot`): a prompt that
//! resumes from a cached prefix must match a cold prefill from position 0 within tight
//! bounded numerical parity (`KL <= 5e-2`, matching first greedy token, and healthy
//! speculation acceptance), even when resuming from `prompt_len - 1` changes prefill chunk
//! cuts. Slot transfers and parking move exact state without changing chunk boundaries, so
//! those keep byte-exact checks. A slot that takes another sequence must drop its entry,
//! and a draft rebuilt for another sequence must drop the draft's state of the entries of a
//! draft with global layers.
//!
//! Needs the checkpoint and about 20 GB of GPU memory, so every test is ignored by
//! default. Each test loads its own model, so run them one at a time:
//!
//! ```sh
//! SIPHON_MODEL=<model-dir> cargo test --release -p siphon-runtime --test prefix -- \
//!     --ignored --nocapture --test-threads 1
//! ```
//!
//! The prompts are slices of the tokens of `reference/out/anyhow-chunked.safetensors` (or
//! `SIPHON_CAPTURE`). The `dflash` tests run the drafter in `SIPHON_DFLASH`, the `dflash2`
//! tests the one in `SIPHON_DFLASH2`, and pass without them. `SIPHON_KV` names the global
//! caches' format (`fp8` unless set, or `bf16`, `nvfp4`, `mixed`), and `SIPHON_KV_POOL_GIB`
//! puts them in a page pool, as the server runs them.

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::{env, fs, path::PathBuf, thread, time::Duration};

use anyhow::{Context as _, ensure};
use safetensors::{Dtype, SafeTensors};
use siphon::{Checkpoint, TextConfig, prefix_hash::prefix_boundary};
use siphon_runtime::{
    Gpu,
    draft::DraftOptions,
    model::{DEFAULT_PREFILL_CHUNK, Model},
    ops::attention::KvFormat,
    spec::{DraftSource, Drafts, Prompt, Speculator, Width, load_draft},
    vmm::{PagePool, Pooled},
    weights::{WeightFormat, Weights},
};

const CAPACITY: usize = 12_288;
/// Tokens each run generates after its first.
const STEPS: usize = 96;
const CHUNK: usize = DEFAULT_PREFILL_CHUNK;
/// Batched steps each batched run takes after its first token.
const BATCH_STEPS: usize = 16;
/// Entries live this long unless a test shortens it.
const TTL: Duration = Duration::from_secs(600);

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

/// Maximum allowed KL(uncut || cached) when chained prefix-cache hits change prefill chunk
/// cuts (`prompt_len - 1` vs multiples of 2,048). Tighter than `tests/prefill.rs`'s
/// single-position `MAX_KL = 0.12`, while missing rings, conv states, or KV chunks diverge
/// by orders of magnitude (`KL > 0.1`..`10.0`).
const MAX_PREFIX_KL: f64 = 5e-2;

/// FNV-1a over the bits of a row of logits (used by exact slot-transfer / parking tests
/// whose chunk cuts never change).
fn hash(row: &[f32]) -> u64 {
    row.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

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

/// What one request produced.
#[derive(Debug)]
struct Run {
    /// The first token's logits.
    logits: Vec<f32>,
    /// The first token and the generated ones.
    tokens: Vec<u32>,
    /// Verify rounds and the rounds that kept each draft.
    rounds: usize,
    accepted_at: Vec<usize>,
}

/// Prefills `prompt` into slot 0, through the prefix cache if `cached`, and speculates
/// `STEPS` tokens. Returns the run and the prompt tokens taken from the cache.
fn run(
    model: &mut Model,
    spec: &mut Speculator,
    prompt: &[u32],
    cached: bool,
) -> anyhow::Result<(Run, usize)> {
    let (first, from_cache) = if cached {
        let mut chunks = Vec::new();
        let (first, from_cache) =
            spec.prefill_cached_with_progress(model, Prompt::text(prompt), CHUNK, |count| {
                chunks.push(count);
            })?;
        // Prefill splits at `prefix_boundary(prompt.len())` (leaving the last token in a
        // 1-token tail chunk) when saving a new entry past `from_cache`.
        let boundary = prefix_boundary(prompt.len());
        let mut expected_chunks = Vec::new();
        let mut at = from_cache;
        while at < prompt.len() {
            let mut end = (at + CHUNK).min(prompt.len());
            if boundary > at && boundary < end {
                end = boundary;
            }
            expected_chunks.push(end - at);
            at = end;
        }
        assert_eq!(chunks, expected_chunks);
        let restore_seconds = spec.last_prefix_restore_seconds();
        if from_cache == 0 {
            assert_eq!(restore_seconds.to_bits(), 0.0f64.to_bits());
        } else {
            assert!(restore_seconds.is_finite() && restore_seconds >= 0.0);
        }
        (first, from_cache)
    } else {
        model.reset()?;
        (spec.prefill(model, prompt, CHUNK)?, 0)
    };
    let logits = model.logits()?;
    let mut tokens = vec![first];
    tokens.extend(spec.generate(model, STEPS, Drafts::Dspark)?);
    tokens.truncate(STEPS + 1);
    let stats = spec.stats();
    Ok((
        Run {
            logits,
            tokens,
            rounds: stats.rounds,
            accepted_at: stats.accepted_at.clone(),
        },
        from_cache,
    ))
}

/// Checks a speculated run against an uncut cold prefill reference (`want`) using tight
/// bounded numerical parity on the first token's logits, first greedy token match, and
/// non-degenerate speculation acceptance.
fn check_run_parity(
    name: &str,
    got: &Run,
    want: &Run,
    from_cache: usize,
    cached: usize,
) -> anyhow::Result<()> {
    ensure!(
        from_cache == cached,
        "{name}: {from_cache} tokens came from the cache, expected {cached}"
    );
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
    let matching_prefix = got
        .tokens
        .iter()
        .zip(&want.tokens)
        .take_while(|(g, w)| g == w)
        .count();
    println!(
        "{name}: {from_cache} cached (expected {cached}), KL {div:.2e}, max_abs {max_abs:.2e}, \
         prefix match {matching_prefix}/{}, rounds {} vs {}",
        want.tokens.len(),
        got.rounds,
        want.rounds
    );
    ensure!(
        div <= MAX_PREFIX_KL,
        "{name}: KL {div:.2e} exceeds {MAX_PREFIX_KL:.2e} (max_abs {max_abs:.2e})"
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

/// Runs `prompt` through the prefix cache and checks that `cached` of its tokens came
/// from the cache and that the run matches `want`, an uncut prefill from position 0.
fn check(
    name: &str,
    model: &mut Model,
    spec: &mut Speculator,
    prompt: &[u32],
    want: &Run,
    cached: usize,
) -> anyhow::Result<()> {
    let (got, from_cache) = run(model, spec, prompt, true)?;
    check_run_parity(name, &got, want, from_cache, cached)
}

/// Loads the model with `slots` sequence slots and a speculator around `drafter`, or the
/// bundled draft.
fn load(
    drafter: Option<&std::path::Path>,
    slots: usize,
    kv: KvFormat,
) -> anyhow::Result<(Gpu, Model, Speculator)> {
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
        kv,
        WeightFormat::Fp8,
    )?;
    model.add_slots(slots - 1)?;
    let source = drafter.map_or(DraftSource::Bundled, DraftSource::Dflash);
    let draft = load_draft(
        &mut model,
        &checkpoint,
        source,
        CAPACITY,
        &DraftOptions::fast(),
    )?;
    let spec = Speculator::with_draft(&model, draft, Width::Fixed(7))?;
    Ok((gpu, model, spec))
}

/// [`load`] with every global cache in a page pool of `pages` pages, as the server runs.
fn load_pooled(slots: usize, pages: usize) -> anyhow::Result<(Gpu, Model, Speculator)> {
    let model_dir = PathBuf::from(env::var_os("SIPHON_MODEL").context("set SIPHON_MODEL")?);
    let gpu = Gpu::new(0)?;
    let config = TextConfig::load(&model_dir)?;
    let passes = config.loop_config.num_passes;
    let checkpoint = Checkpoint::open(&model_dir)?;
    let weights = Weights::load(&checkpoint, &config, gpu.stream())?;
    let pool = PagePool::new(gpu.context(), pages)?;
    let mut model = Model::with_kv_pool(
        &gpu,
        config,
        weights,
        passes,
        CAPACITY,
        served()?,
        WeightFormat::Fp8,
        Some(pool),
    )?;
    model.add_slots(slots - 1)?;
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

/// Tokens and per-step logits hashes of a sequence decoded in batched steps.
type Steps = (Vec<u32>, Vec<u64>);

/// Runs `steps` batched steps of `rows`, `(slot, last token)`, and appends each row's token
/// and logits hash to `out`, by row.
fn batch_steps(
    model: &mut Model,
    rows: &mut [(usize, u32)],
    out: &mut [&mut Steps],
    steps: usize,
) -> anyhow::Result<()> {
    let vocab = model.config().unpadded_vocab_size;
    for _ in 0..steps {
        let next = model.step_batch(rows)?;
        let logits = model.batch_logits(rows.len())?;
        for (r, token) in next.into_iter().enumerate() {
            out[r].0.push(token);
            out[r].1.push(hash(&logits[r * vocab..(r + 1) * vocab]));
            rows[r].1 = token;
        }
    }
    Ok(())
}

/// Reads `bytes` bytes at device address `ptr`.
fn read_device(ptr: u64, bytes: usize) -> anyhow::Result<Vec<u8>> {
    let mut out = vec![0u8; bytes];
    // SAFETY: the caller passes a mapped device range of `bytes` bytes.
    unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut out, ptr) }?;
    Ok(out)
}

/// The bytes of slot `slot`'s global caches below its position, and of its rings and conv
/// states.
fn slot_bytes(model: &Model, slot: usize) -> anyhow::Result<Vec<Vec<u8>>> {
    model.stream().synchronize()?;
    let position = model.slot_position(slot)?;
    let kv = model.global_kv(slot)?;
    let mut out = Vec::new();
    for (&cache, &bytes) in kv.caches.iter().zip(&kv.position_bytes) {
        out.push(read_device(cache, position * bytes)?);
    }
    for span in model.local_spans(slot)? {
        out.push(read_device(span.ptr, span.bytes)?);
    }
    Ok(out)
}

/// `Model::transfer_slot` moves a sequence to another slot, by copying while the pool has
/// pages free and by moving its pages when it does not: either way the new slot holds the
/// same bytes and decodes the same tokens, and a page move leaves the old slot no pages.
#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn transfer_moves_a_sequence_exactly() -> anyhow::Result<()> {
    let (_gpu, mut model, _spec) = load_pooled(4, 512)?;
    let capture = capture_tokens()?;
    let p = &capture[..4500];
    model.reset_slot(3)?;
    let first = model.prefill_slot(3, p, CHUNK)?;
    let mut want: Steps = Default::default();
    batch_steps(&mut model, &mut [(3, first)], &mut [&mut want], 8)?;
    model.unmap_slot_from(3, 0)?;
    model.reset_slot(1)?;
    model.prefill_slot(1, p, CHUNK)?;
    let before = slot_bytes(&model, 1)?;
    let same = |model: &Model, to: usize, how: &str| -> anyhow::Result<()> {
        let after = slot_bytes(model, to)?;
        for (i, (a, b)) in before.iter().zip(&after).enumerate() {
            ensure!(a == b, "buffer {i} differs after a {how} into slot {to}");
        }
        Ok(())
    };
    // A copy: the pool has the pages.
    model.transfer_slot(1, 2)?;
    same(&model, 2, "copy")?;
    // A page move: other memory takes the pool's pages until one fewer is free than a
    // copy needs. A slot alone cannot: an NVFP4 slot of the capacity holds 144 pages.
    let pool = model.kv_pool().context("pooled")?;
    let page = pool.page_bytes();
    let take = (pool.free_pages() + 1).saturating_sub(model.pages_for(p.len()));
    let mut filler = Pooled::reserve(pool, take * page)?;
    filler.map_to(take * page, model.stream())?;
    let free = model.kv_pool().context("pooled")?.free_pages();
    ensure!(
        free < model.pages_for(p.len()),
        "{free} pages are still free"
    );
    model.transfer_slot(2, 0)?;
    same(&model, 0, "page move")?;
    ensure!(
        model.slot_pages(2)? == 0,
        "slot 2 keeps its pages after a page move"
    );
    drop(filler);
    model.transfer_slot(0, 1)?;
    same(&model, 1, "copy back")?;
    let mut got: Steps = Default::default();
    batch_steps(&mut model, &mut [(1, first)], &mut [&mut got], 8)?;
    ensure!(got == want, "the moved sequence decodes other tokens");
    // An idle slot that returned its rings and the pages past its first chunk, as the
    // server leaves one for its prefix cache entry, moves what it kept. Copying the
    // returned rings once crashed the driver.
    model.reset_slot(1)?;
    model.prefill_slot(1, p, CHUNK)?;
    model.unmap_slot_from(1, CHUNK)?;
    model.transfer_slot(1, 2)?;
    let kv = model.global_kv(2)?;
    let kept = slot_bytes(&model, 2)?;
    for (i, ((a, b), bytes)) in before.iter().zip(&kept).zip(&kv.position_bytes).enumerate() {
        ensure!(
            a[..CHUNK * bytes] == b[..],
            "global cache {i} differs below the kept chunk"
        );
    }
    println!("transfers kept every byte");
    Ok(())
}

/// Sequences swapped out to the host tier and back (`Speculator::park`, `unpark`), as the
/// server's round robin does, continue with the tokens and logits of sequences that never
/// left their slot: one parked mid-decode and returned to another slot after a second
/// sequence took its pages, one parked mid-prefill. The pool's pages all return.
#[test]
#[ignore = "needs the checkpoint and a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "exercises mid-decode and mid-prefill park/unpark with byte-exact verification"
)]
fn parked_sequences_return_exactly() -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load_pooled(3, 512)?;
    let capture = capture_tokens()?;
    let p = &capture[..4500];
    let q = &capture[2000..5000];
    let total = model.kv_pool().context("pooled")?.total_pages();

    // The references: each alone in slot 1, never moved.
    let mut want_p: Steps = (Vec::new(), Vec::new());
    model.reset_slot(1)?;
    let first = model.prefill_slot(1, p, CHUNK)?;
    let (want_token, want_first) = (first, hash(&model.logits()?));
    batch_steps(&mut model, &mut [(1, first)], &mut [&mut want_p], 40)?;
    let mut want_q: Steps = (Vec::new(), Vec::new());
    model.reset_slot(1)?;
    let first_q = model.prefill_slot(1, q, CHUNK)?;
    batch_steps(&mut model, &mut [(1, first_q)], &mut [&mut want_q], 20)?;
    model.reset_slot(1)?;

    spec.enable_prefix_cache(&model, 2, TTL)?;
    spec.enable_host_cache(&model, HOST_BYTES)?;

    // `p` decodes 20 steps in slot 1, then leaves for the host tier.
    let (slot, cached) = spec.claim_slot(&mut model, p, CHUNK, &[])?;
    ensure!(cached == 0, "nothing is cached yet");
    let first = prefill_batched(&mut model, &mut spec, slot, p, 0, &[])?;
    ensure!(first == want_token, "p's first token differs");
    let mut got_p: Steps = (Vec::new(), Vec::new());
    batch_steps(&mut model, &mut [(slot, first)], &mut [&mut got_p], 20)?;
    let fed: Vec<u32> = p
        .iter()
        .chain(&[first])
        .chain(&got_p.0[..19])
        .copied()
        .collect();
    let before_park = slot_bytes(&model, slot)?;
    let id = spec
        .park(&mut model, slot, &fed, p.len())?
        .context("p fits the host tier")?;
    ensure!(
        model.slot_position(slot)? == 0,
        "the parked slot keeps its sequence"
    );

    // `q` takes slot 1's pages and decodes, then `p` returns to another slot and both run.
    let (slot_q, _) = spec.claim_slot(&mut model, q, CHUNK, &[])?;
    let first_q = prefill_batched(&mut model, &mut spec, slot_q, q, 0, &[])?;
    let mut got_q: Steps = (Vec::new(), Vec::new());
    batch_steps(&mut model, &mut [(slot_q, first_q)], &mut [&mut got_q], 10)?;
    // Not the slot it left, so that it returns to other addresses.
    let (slot_p, position) = spec.unpark(&mut model, id, &[slot_q, slot])?;
    ensure!(
        position == fed.len(),
        "p returned at {position}, not {}",
        fed.len()
    );
    ensure!(slot_p != slot, "p returns to another slot than it left");
    // Prove park -> unpark preserved every byte of global KV, sliding rings, and conv states.
    let after_unpark = slot_bytes(&model, slot_p)?;
    for (i, (a, b)) in before_park.iter().zip(&after_unpark).enumerate() {
        ensure!(
            a == b,
            "parked buffer {i} differs after unpark into slot {slot_p}"
        );
    }
    let last_p = *got_p.0.last().context("p decoded")?;
    let last_q = *got_q.0.last().context("q decoded")?;
    let mut rows = [(slot_p, last_p), (slot_q, last_q)];
    let (mut more_p, mut more_q): (Steps, Steps) = Default::default();
    batch_steps(&mut model, &mut rows, &mut [&mut more_p, &mut more_q], 10)?;
    got_p.0.extend(more_p.0);
    got_p.1.extend(more_p.1);
    got_q.0.extend(more_q.0);
    got_q.1.extend(more_q.1);
    ensure!(got_p.0 == want_p.0[..30], "p's tokens differ after a swap");
    ensure!(
        got_q.0 == want_q.0,
        "q's tokens differ beside a returned sequence"
    );

    // `p` again from position 0, parked after its first chunk, then prefilled to the end.
    for s in [slot_p, slot_q] {
        spec.evict_slot(&mut model, s, 0)?;
    }
    let (slot, _) = spec.claim_slot(&mut model, &capture[..4499], CHUNK, &[])?;
    model.reset_slot(slot)?;
    model.prefill_slot(slot, &p[..CHUNK], CHUNK)?;
    let id = spec
        .park(&mut model, slot, &p[..CHUNK], p.len())?
        .context("a chunk fits the host tier")?;
    let (slot, position) = spec.unpark(&mut model, id, &[])?;
    ensure!(position == CHUNK, "the prefill returned at {position}");
    model.prefill_slot(slot, &p[CHUNK..2 * CHUNK], CHUNK)?;
    let first = model.prefill_slot(slot, &p[2 * CHUNK..], CHUNK)?;
    ensure!(
        first == want_token,
        "the first token differs after a swap mid-prefill"
    );
    ensure!(
        hash(&model.logits()?) == want_first,
        "the first token's logits differ after a swap mid-prefill"
    );
    for s in 0..model.slots() {
        spec.evict_slot(&mut model, s, 0)?;
    }
    spec.trim_draft(&model)?;
    let free = model.kv_pool().context("pooled")?.free_pages();
    ensure!(
        free == total,
        "{free} of {total} pages are free after every slot left"
    );
    println!("parked sequences returned exactly; {total} pages all free");
    Ok(())
}

/// The served cache: `SIPHON_KV`, FP8 unless set.
fn served() -> anyhow::Result<KvFormat> {
    env::var("SIPHON_KV").map_or(Ok(KvFormat::Fp8), |kv| {
        kv.parse().map_err(|e| anyhow::anyhow!("SIPHON_KV: {e}"))
    })
}

fn prefix_cache_matches_prefill(
    drafter: Option<&std::path::Path>,
    kv: KvFormat,
) -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load(drafter, 2, kv)?;

    let capture = capture_tokens()?;
    ensure!(
        capture.len() >= 9000,
        "the capture has {} tokens",
        capture.len()
    );
    // `a` then `f`, a later turn of the same text; `g` shares `a`'s first 4,500 tokens.
    let a = &capture[..5000];
    let f = &capture[..9000];
    let g: Vec<u32> = capture[..4500]
        .iter()
        .chain(&capture[6000..8000])
        .copied()
        .collect();
    let mut want = Vec::new();
    for prompt in [a, f, &g] {
        want.push(run(&mut model, &mut spec, prompt, false)?.0);
    }
    let [want_a, want_f, want_g] = want.try_into().map_err(|_| anyhow::anyhow!("three runs"))?;

    let bytes = spec.enable_prefix_cache(&model, 2, TTL)?;
    println!("prefix cache: {} MiB", bytes >> 20);
    let held_a = prefix_boundary(a.len());
    let held_g = prefix_boundary(g.len());
    check("a, empty cache", &mut model, &mut spec, a, &want_a, 0)?;
    check("f after a", &mut model, &mut spec, f, &want_f, held_a)?;
    // The cache now holds f up to prefix_boundary(f.len()), which g does not start with.
    check("g after f", &mut model, &mut spec, &g, &want_g, 0)?;
    check("g again", &mut model, &mut spec, &g, &want_g, held_g)?;

    // A batch that continues slot 0's sequence beside another keeps the cache. The tokens
    // fed to slot 0 do not matter here, only that it writes from its position on.
    let mut last = want_g.tokens[0];
    model.reset_slot(1)?;
    let mut other = model.prefill_slot(1, &capture[..700], CHUNK)?;
    for _ in 0..8 {
        let next = model.step_batch(&[(1, other), (0, last)])?;
        (other, last) = (next[0], next[1]);
    }
    check(
        "g after a batch beside it",
        &mut model,
        &mut spec,
        &g,
        &want_g,
        held_g,
    )?;

    // A batched request that takes slot 0 empties it.
    model.reset_slot(0)?;
    model.prefill_slot(0, &capture[..700], CHUNK)?;
    check(
        "g after slot 0 took another sequence",
        &mut model,
        &mut spec,
        &g,
        &want_g,
        0,
    )?;

    // A draft rebuilt for another sequence keeps only the rings of a draft without global
    // layers, such as DFlash 2.
    check("g again", &mut model, &mut spec, &g, &want_g, held_g)?;
    spec.rebuild(&mut model, 1, 0, Prompt::text(&capture[..700]))?;
    let kept = if global_draft(drafter) { 0 } else { held_g };
    check(
        "g after a rebuild",
        &mut model,
        &mut spec,
        &g,
        &want_g,
        kept,
    )?;
    Ok(())
}

/// Whether the draft keeps global layers: all but DFlash 2.
fn global_draft(drafter: Option<&std::path::Path>) -> bool {
    drafter.is_none_or(|dir| {
        fs::read_to_string(dir.join("config.json")).is_ok_and(|c| !c.contains("DFlash2DraftModel"))
    })
}

/// What one batched request produced: the first token's logits and its tokens.
#[derive(Debug)]
struct Batched {
    logits: Vec<f32>,
    tokens: Vec<u32>,
}

/// A batched request from position 0 in slot 1, as reference: one prefill, then
/// `BATCH_STEPS` one-row batched steps.
fn batched_from_zero(model: &mut Model, prompt: &[u32]) -> anyhow::Result<Batched> {
    model.reset_slot(1)?;
    let mut tokens = vec![model.prefill_slot(1, prompt, CHUNK)?];
    let logits = model.logits()?;
    for _ in 0..BATCH_STEPS {
        let last = tokens.last().copied().unwrap_or_default();
        tokens.push(model.step_batch(&[(1, last)])?[0]);
    }
    Ok(Batched { logits, tokens })
}

/// Prefills `prompt` into slot `slot` from `start` in chunks, as the server does between
/// batched steps, and keeps its state in the cache at `prefix_boundary(prompt.len())`.
/// Returns the first token.
fn prefill_batched(
    model: &mut Model,
    spec: &mut Speculator,
    slot: usize,
    prompt: &[u32],
    start: usize,
    busy: &[usize],
) -> anyhow::Result<u32> {
    let boundary = prefix_boundary(prompt.len());
    let mut at = start;
    loop {
        let mut end = (at + CHUNK).min(prompt.len());
        if boundary > at && boundary < end {
            end = boundary;
        }
        let first = model.prefill_slot(slot, &prompt[at..end], CHUNK)?;
        at = end;
        if end == boundary && end > start {
            spec.save_prefix(model, slot, prompt, CHUNK, busy)?;
        }
        if end == prompt.len() {
            return Ok(first);
        }
    }
}

/// Runs `prompts` as one batch, as the server does: each takes a slot from the cache and
/// prefills, then all decode `BATCH_STEPS` batched steps together. Returns each one's run,
/// slot and cached tokens.
fn serve_batch(
    model: &mut Model,
    spec: &mut Speculator,
    prompts: &[&[u32]],
) -> anyhow::Result<Vec<(Batched, usize, usize)>> {
    let mut busy = Vec::new();
    let mut runs = Vec::new();
    for prompt in prompts {
        let (slot, cached) = spec.claim_slot(model, prompt, CHUNK, &busy)?;
        busy.push(slot);
        let first = prefill_batched(model, spec, slot, prompt, cached, &busy)?;
        let logits = model.logits()?;
        runs.push((
            Batched {
                logits,
                tokens: vec![first],
            },
            slot,
            cached,
        ));
    }
    for _ in 0..BATCH_STEPS {
        let rows: Vec<(usize, u32)> = runs
            .iter()
            .map(|(r, slot, _)| (*slot, r.tokens.last().copied().unwrap_or_default()))
            .collect();
        let next = model.step_batch(&rows)?;
        for ((r, ..), token) in runs.iter_mut().zip(next) {
            r.tokens.push(token);
        }
    }
    Ok(runs)
}

/// Runs `prompt` as the server runs a request that arrives at an idle server. From an
/// entry with the draft's state, or none, it speculates in slot 0 through
/// `prefill_cached`. From an entry without it, it prefills as a batch of one in the entry's
/// slot, then moves to slot 0, rebuilds the draft and speculates (the server's
/// `speculate_again`). Returns the run, the cached tokens and the path it took.
fn serve_alone(
    model: &mut Model,
    spec: &mut Speculator,
    prompt: &[u32],
) -> anyhow::Result<(Run, usize, &'static str)> {
    let hit = spec.prefix_lookup(model, prompt, CHUNK, &[]);
    let (first, logits, cached, path) = if hit.is_some_and(|h| !h.draft) {
        let (slot, cached) = spec.claim_slot(model, prompt, CHUNK, &[])?;
        ensure!(
            hit.is_some_and(|h| h.slot.is_none_or(|s| s == slot)),
            "the batch took another slot"
        );
        let first = prefill_batched(model, spec, slot, prompt, cached, &[slot])?;
        let logits = model.logits()?;
        spec.move_to_slot0(model, slot)?;
        let free = spec.idle_slot(model, &[0]).context("no idle slot")?;
        spec.rebuild(model, free, 0, Prompt::text(prompt))?;
        spec.resume(model, first)?;
        let path = if hit.is_some_and(|h| h.slot.is_none()) {
            "from host memory as a batch of one, rebuild"
        } else {
            "batch of one, rebuild"
        };
        (first, logits, cached, path)
    } else {
        let path = match hit.map(|h| h.slot) {
            Some(None) => "from host memory with the draft's state",
            Some(Some(0)) => "in slot 0 with the draft's rings",
            Some(Some(_)) => "moved to slot 0 with the draft's rings",
            None => "from position 0",
        };
        let (first, cached) = spec.prefill_cached(model, Prompt::text(prompt), CHUNK)?;
        (first, model.logits()?, cached, path)
    };
    let mut tokens = vec![first];
    tokens.extend(spec.generate(model, STEPS, Drafts::Dspark)?);
    tokens.truncate(STEPS + 1);
    let stats = spec.stats();
    Ok((
        Run {
            logits,
            tokens,
            rounds: stats.rounds,
            accepted_at: stats.accepted_at.clone(),
        },
        cached,
        path,
    ))
}

/// Checks a batched run against an uncut cold reference (`want`) using bounded numerical
/// parity on the first token's logits and first greedy token agreement.
fn check_batched_parity(
    name: &str,
    got: &Batched,
    want: &Batched,
    from_cache: usize,
    cached: usize,
) -> anyhow::Result<()> {
    ensure!(
        from_cache == cached,
        "{name}: {from_cache} tokens came from the cache, expected {cached}"
    );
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
    let matching_prefix = got
        .tokens
        .iter()
        .zip(&want.tokens)
        .take_while(|(g, w)| g == w)
        .count();
    println!(
        "{name}: {from_cache} cached (expected {cached}), KL {div:.2e}, max_abs {max_abs:.2e}, \
         prefix match {matching_prefix}/{}",
        want.tokens.len()
    );
    ensure!(
        div <= MAX_PREFIX_KL,
        "{name}: KL {div:.2e} exceeds {MAX_PREFIX_KL:.2e} (max_abs {max_abs:.2e})"
    );
    ensure!(
        got.tokens[0] == want.tokens[0],
        "{name}: first token {} != {}",
        got.tokens[0],
        want.tokens[0]
    );
    ensure!(
        got.tokens.len() == want.tokens.len(),
        "{name}: token count {} != {}",
        got.tokens.len(),
        want.tokens.len()
    );
    Ok(())
}

/// Several conversations through a cache of one entry per slot: lone turns that alternate
/// between three conversations and each hit their own entry, batched hits, eviction, the
/// time to live, and a slot that another conversation takes.
#[expect(clippy::too_many_lines, reason = "one scenario, step by step")]
fn prefix_cache_entries(drafter: Option<&std::path::Path>, kv: KvFormat) -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load(drafter, 4, kv)?;
    let capture = capture_tokens()?;
    ensure!(
        capture.len() >= 9000,
        "the capture has {} tokens",
        capture.len()
    );
    // Three turns each of conversations A, B and C, then D, E and F, which start
    // elsewhere in the text.
    let turn = |from: usize, len: usize| capture[from..from + len].to_vec();
    let lengths = [2300, 4500, 6600];
    let conversations: Vec<Vec<Vec<u32>>> = [0, 1000, 2000]
        .iter()
        .map(|&from| lengths.iter().map(|&len| turn(from, len)).collect())
        .collect();
    let (d, e, f) = (turn(3000, 4500), turn(4000, 2300), turn(5000, 2300));

    let mut alone = Vec::new();
    for turns in &conversations {
        let mut runs = Vec::new();
        for prompt in turns {
            runs.push(run(&mut model, &mut spec, prompt, false)?.0);
        }
        alone.push(runs);
    }
    let mut batch = Vec::new();
    for prompt in [
        &conversations[0][2],
        &conversations[1][2],
        &conversations[2][2],
        &d,
        &e,
        &f,
    ] {
        batch.push(batched_from_zero(&mut model, prompt)?);
    }
    let [batch_a, batch_b, batch_c, batch_d, batch_e, batch_f] =
        batch.try_into().map_err(|_| anyhow::anyhow!("six runs"))?;

    let bytes = spec.enable_prefix_cache(&model, 4, TTL)?;
    println!("prefix cache: 4 entries, {} MiB", bytes >> 20);
    let names = ["A", "B", "C"];

    // Lone turns alternate between the conversations; from the second turn on each starts
    // with its own entry, which another slot holds by then.
    let expected_cached = [0, prefix_boundary(lengths[0]), prefix_boundary(lengths[1])];
    let held_turn3 = prefix_boundary(lengths[2]);
    for t in 0..3 {
        for (c, turns) in conversations.iter().enumerate() {
            let (got, cached, path) = serve_alone(&mut model, &mut spec, &turns[t])?;
            let name = format!("{}{} alone ({path})", names[c], t + 1);
            check_run_parity(&name, &got, &alone[c][t], cached, expected_cached[t])?;
        }
    }

    // The same prompts batched: each prefills only its final token past the cached boundary
    // (shorter than the sliding window, where a stale ring would show immediately).
    let prompts = [
        &conversations[0][2][..],
        &conversations[1][2],
        &conversations[2][2],
    ];
    let runs = serve_batch(&mut model, &mut spec, &prompts)?;
    for ((got, _, cached), (name, want)) in
        runs.iter()
            .zip([("A3", &batch_a), ("B3", &batch_b), ("C3", &batch_c)])
    {
        check_batched_parity(&format!("{name} batched"), got, want, *cached, held_turn3)?;
    }
    // D takes the slot without an entry beside A.
    let runs = serve_batch(&mut model, &mut spec, &[&d, &conversations[0][2]])?;
    check_batched_parity("D batched beside A3", &runs[0].0, &batch_d, runs[0].2, 0)?;
    check_batched_parity(
        "A3 batched beside D",
        &runs[1].0,
        &batch_a,
        runs[1].2,
        held_turn3,
    )?;

    // Every slot holds an entry, so E takes the least recently used one, B's.
    let runs = serve_batch(&mut model, &mut spec, &[&e])?;
    check_batched_parity("E batched", &runs[0].0, &batch_e, runs[0].2, 0)?;
    let (got, cached, path) = serve_alone(&mut model, &mut spec, &conversations[1][2])?;
    check_run_parity(
        &format!("B3 alone after E took its slot ({path})"),
        &got,
        &alone[1][2],
        cached,
        0,
    )?;
    let (got, cached, path) = serve_alone(&mut model, &mut spec, &conversations[0][2])?;
    check_run_parity(
        &format!("A3 alone ({path})"),
        &got,
        &alone[0][2],
        cached,
        held_turn3,
    )?;

    // An entry unused for longer than its time to live is gone.
    spec.set_prefix_ttl(Duration::from_secs(2));
    thread::sleep(Duration::from_millis(2500));
    let (got, cached, path) = serve_alone(&mut model, &mut spec, &conversations[0][2])?;
    check_run_parity(
        &format!("A3 alone after its entry expired ({path})"),
        &got,
        &alone[0][2],
        cached,
        0,
    )?;
    spec.set_prefix_ttl(TTL);

    // F runs while every other slot is busy, so it takes A's slot; A then misses.
    let a_slot = spec
        .prefix_lookup(&model, &conversations[0][2], CHUNK, &[])
        .and_then(|h| h.slot)
        .context("A3 has an entry")?;
    let busy: Vec<usize> = (0..4).filter(|&s| s != a_slot).collect();
    let (slot, cached) = spec.claim_slot(&mut model, &f, CHUNK, &busy)?;
    ensure!(slot == a_slot, "F took slot {slot}, not A's slot {a_slot}");
    let first = prefill_batched(&mut model, &mut spec, slot, &f, cached, &[slot])?;
    let f_logits = model.logits()?;
    let f_kl = kl(&batch_f.logits, &f_logits);
    ensure!(
        first == batch_f.tokens[0] && f_kl <= MAX_PREFIX_KL,
        "F differs from position 0 (token {first} vs {}, KL {f_kl:.2e})",
        batch_f.tokens[0]
    );
    let (got, cached, path) = serve_alone(&mut model, &mut spec, &conversations[0][2])?;
    check_run_parity(
        &format!("A3 alone after F took its slot ({path})"),
        &got,
        &alone[0][2],
        cached,
        0,
    )?;

    // A reset of the slot drops its entry too.
    let slot = spec
        .prefix_lookup(&model, &conversations[0][2], CHUNK, &[])
        .and_then(|h| h.slot)
        .context("A3 has an entry")?;
    model.reset_slot(slot)?;
    let (got, cached, path) = serve_alone(&mut model, &mut spec, &conversations[0][2])?;
    check_run_parity(
        &format!("A3 alone after its slot was reset ({path})"),
        &got,
        &alone[0][2],
        cached,
        0,
    )?;
    Ok(())
}

/// Bytes of host memory the host cache tests page-lock.
const HOST_BYTES: usize = 2 << 30;
/// The paths of [`serve_alone`] from no entry and from a host entry with the draft's state.
const MISS: &str = "from position 0";
const HOST: &str = "from host memory with the draft's state";

/// The prefix cache's host tier (`Speculator::enable_host_cache`): with one device entry
/// for two slots, every conversation loses its device entry to the next one, and must come
/// back from host memory equal to a prefill from position 0: alone with the draft's state,
/// batched without it, extended past its boundary, sharing chunks with a conversation of
/// the same start, and through a batch of one whose rebuild then gives the host entry the
/// draft's state. Most remainders after the restored boundary are shorter than the
/// 1,024-slot window, where a stale ring would show.
#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "one scenario, step by step, over the turns of named conversations"
)]
fn host_cache_matches_prefill(
    drafter: Option<&std::path::Path>,
    kv: KvFormat,
) -> anyhow::Result<()> {
    let (_gpu, mut model, mut spec) = load(drafter, 2, kv)?;
    let capture = capture_tokens()?;
    ensure!(
        capture.len() >= 9000,
        "the capture has {} tokens",
        capture.len()
    );
    let a = &capture[..4500];
    let a1 = &capture[..4900];
    let a2 = &capture[..7000];
    let a3 = &capture[..8500];
    let a4 = &capture[..8700];
    let b = &capture[1000..5600];
    let b1 = &capture[1000..6000];
    let c = &capture[3000..7600];
    let c1 = &capture[3000..8000];
    // `g` shares `a`'s first 4,300 tokens, so two chunks of its global caches.
    let g: Vec<u32> = capture[..4300]
        .iter()
        .chain(&capture[6000..8000])
        .copied()
        .collect();
    let g1: Vec<u32> = g.iter().chain(&capture[8000..8300]).copied().collect();

    let mut alone = Vec::new();
    for prompt in [a1, a2, a4, b1, &g1] {
        alone.push(run(&mut model, &mut spec, prompt, false)?.0);
    }
    let [want_a1, want_a2, want_a4, want_b1, want_g1] =
        alone.try_into().map_err(|_| anyhow::anyhow!("five runs"))?;
    let mut batch = Vec::new();
    for prompt in [a3, b1, c1] {
        batch.push(batched_from_zero(&mut model, prompt)?);
    }
    let [batch_a3, batch_b1, batch_c1] = batch
        .try_into()
        .map_err(|_| anyhow::anyhow!("three runs"))?;

    spec.enable_prefix_cache(&model, 1, TTL)?;
    let (chunks, chunk_bytes) = spec.enable_host_cache(&model, HOST_BYTES)?;
    println!(
        "host cache: {chunks} chunks of {} MiB, one device entry",
        chunk_bytes >> 20
    );
    let notes = |spec: &mut Speculator| {
        for line in spec.cache_notes() {
            println!("  {line}");
        }
    };
    let held = |prompt: &[u32]| prefix_boundary(prompt.len());
    let alone_turn = |name: &str,
                      model: &mut Model,
                      spec: &mut Speculator,
                      prompt: &[u32],
                      want: Option<&Run>,
                      cached: usize,
                      path: &str|
     -> anyhow::Result<()> {
        let (got, from_cache, took) = serve_alone(model, spec, prompt)?;
        notes(spec);
        let name = format!("{name} alone ({took})");
        ensure!(took == path, "{name}: expected the path {path}");
        if let Some(want) = want {
            check_run_parity(&name, &got, want, from_cache, cached)?;
        } else {
            println!("{name}: {from_cache} cached");
            ensure!(
                from_cache == cached,
                "{name}: {from_cache} cached, expected {cached}"
            );
        }
        Ok(())
    };
    alone_turn("A", &mut model, &mut spec, a, None, 0, MISS)?;
    // B takes the one device entry, so A lives only in host memory.
    alone_turn("B", &mut model, &mut spec, b, None, 0, MISS)?;
    // 401 tokens past the restored boundary (fewer than a 1,024-slot window).
    alone_turn(
        "A1",
        &mut model,
        &mut spec,
        a1,
        Some(&want_a1),
        held(a),
        HOST,
    )?;
    alone_turn(
        "B1",
        &mut model,
        &mut spec,
        b1,
        Some(&want_b1),
        held(b),
        HOST,
    )?;
    // A2 prefills past A1's boundary and saves a new entry, sharing A1's full chunks.
    alone_turn(
        "A2",
        &mut model,
        &mut spec,
        a2,
        Some(&want_a2),
        held(a1),
        HOST,
    )?;
    // G shares A2's first two full chunks.
    alone_turn("G", &mut model, &mut spec, &g, None, 0, MISS)?;
    alone_turn("C", &mut model, &mut spec, c, None, 0, MISS)?;
    alone_turn(
        "G1",
        &mut model,
        &mut spec,
        &g1,
        Some(&want_g1),
        held(&g),
        HOST,
    )?;
    alone_turn(
        "A2 again",
        &mut model,
        &mut spec,
        a2,
        Some(&want_a2),
        held(a2),
        HOST,
    )?;

    // Batched requests restore without the draft's state; B1 and C1 each prefill fewer
    // tokens than a window past their boundary.
    let runs = serve_batch(&mut model, &mut spec, &[b1, c1])?;
    notes(&mut spec);
    check_batched_parity("B1 batched", &runs[0].0, &batch_b1, runs[0].2, held(b1))?;
    check_batched_parity("C1 batched", &runs[1].0, &batch_c1, runs[1].2, held(c))?;
    // A3 restores A2 and saves its own entry from the batch, without the draft's state.
    let runs = serve_batch(&mut model, &mut spec, &[a3])?;
    notes(&mut spec);
    check_batched_parity("A3 batched", &runs[0].0, &batch_a3, runs[0].2, held(a2))?;
    // B1 takes the device entry; A4 then finds A3's host entry without the draft's state,
    // runs as a batch of one, and its rebuild gives the host entry the draft's state.
    alone_turn(
        "B1",
        &mut model,
        &mut spec,
        b1,
        Some(&want_b1),
        held(b1),
        HOST,
    )?;
    alone_turn(
        "A4",
        &mut model,
        &mut spec,
        a4,
        Some(&want_a4),
        held(a3),
        "from host memory as a batch of one, rebuild",
    )?;
    alone_turn(
        "B1",
        &mut model,
        &mut spec,
        b1,
        Some(&want_b1),
        held(b1),
        HOST,
    )?;
    alone_turn(
        "A4 again",
        &mut model,
        &mut spec,
        a4,
        Some(&want_a4),
        held(a4),
        HOST,
    )?;
    Ok(())
}

/// The host tier through disk (`Speculator::save_host_cache`, `load_host_cache`): entries
/// saved to files and read back into a new host tier, with every slot reset, restore as a
/// prefill from position 0 would, with 804 and 904 tokens past their boundaries. A
/// manifest of another identity is discarded with its files, and a directory without a
/// manifest, as a save that stopped midway leaves it, loads nothing.
fn host_cache_round_trips(drafter: Option<&std::path::Path>, kv: KvFormat) -> anyhow::Result<()> {
    use siphon_runtime::spec::DiskLoaded;

    let (_gpu, mut model, mut spec) = load(drafter, 2, kv)?;
    let capture = capture_tokens()?;
    let (a, a1) = (&capture[..4500], &capture[..4900]);
    let (b, b1) = (&capture[1000..5600], &capture[1000..6000]);
    let want_a = run(&mut model, &mut spec, a1, false)?.0;
    let want_b = run(&mut model, &mut spec, b1, false)?.0;
    let dir = env::temp_dir().join(format!("siphon-host-cache-test-{}", std::process::id()));
    let identity = serde_json::json!({"test": "host cache round trip"});

    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, HOST_BYTES)?;
    serve_alone(&mut model, &mut spec, a)?;
    serve_alone(&mut model, &mut spec, b)?;
    let saved = spec.save_host_cache(&model, &dir, &identity)?;
    println!("saved {saved:?}");
    ensure!(saved.entries == 2, "saved {} entries, not 2", saved.entries);

    // A new process in all but name: a new cache, and no slot holds anything.
    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, HOST_BYTES)?;
    for slot in 0..model.slots() {
        model.reset_slot(slot)?;
    }
    let loaded = spec.load_host_cache(&dir, &identity)?;
    println!("loaded {loaded:?}");
    ensure!(
        matches!(
            loaded,
            DiskLoaded::Loaded {
                entries: 2,
                skipped: 0,
                ..
            }
        ),
        "loaded {loaded:?}"
    );
    for (name, before, prompt, want) in [("A1", a, a1, &want_a), ("B1", b, b1, &want_b)] {
        let (got, cached, path) = serve_alone(&mut model, &mut spec, prompt)?;
        ensure!(path == HOST, "{name} took the path {path}");
        check_run_parity(
            &format!("{name} after a restart"),
            &got,
            want,
            cached,
            prefix_boundary(before.len()),
        )?;
    }

    // Another identity: the directory goes.
    spec.save_host_cache(&model, &dir, &identity)?;
    let other = serde_json::json!({"test": "another checkpoint"});
    let loaded = spec.load_host_cache(&dir, &other)?;
    println!("with another identity: {loaded:?}");
    ensure!(matches!(loaded, DiskLoaded::Discarded(_)), "{loaded:?}");
    let left = fs::read_dir(&dir)?.count();
    ensure!(left == 0, "{left} files left after the discard");
    let loaded = spec.load_host_cache(&dir, &identity)?;
    ensure!(matches!(loaded, DiskLoaded::Missing), "{loaded:?}");

    // A save that stopped before its manifest loads nothing.
    spec.save_host_cache(&model, &dir, &identity)?;
    fs::remove_file(dir.join("manifest.json"))?;
    let loaded = spec.load_host_cache(&dir, &identity)?;
    ensure!(matches!(loaded, DiskLoaded::Missing), "{loaded:?}");
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_round_trips_bundled() -> anyhow::Result<()> {
    host_cache_round_trips(None, served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_round_trips_dflash2() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH2") else {
        println!("SIPHON_DFLASH2 is not set; skipped");
        return Ok(());
    };
    host_cache_round_trips(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_matches_prefill_bundled() -> anyhow::Result<()> {
    host_cache_matches_prefill(None, served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_matches_prefill_dflash2() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH2") else {
        println!("SIPHON_DFLASH2 is not set; skipped");
        return Ok(());
    };
    host_cache_matches_prefill(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_entries_bundled() -> anyhow::Result<()> {
    prefix_cache_entries(None, served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_entries_dflash2() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH2") else {
        println!("SIPHON_DFLASH2 is not set; skipped");
        return Ok(());
    };
    prefix_cache_entries(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_matches_prefill_dflash2() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH2") else {
        println!("SIPHON_DFLASH2 is not set; skipped");
        return Ok(());
    };
    prefix_cache_matches_prefill(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_matches_prefill_bundled() -> anyhow::Result<()> {
    prefix_cache_matches_prefill(None, served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_matches_prefill_dflash() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH") else {
        println!("SIPHON_DFLASH is not set; skipped");
        return Ok(());
    };
    prefix_cache_matches_prefill(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_entries_nvfp4() -> anyhow::Result<()> {
    prefix_cache_entries(None, KvFormat::Nvfp4)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn prefix_cache_entries_mixed() -> anyhow::Result<()> {
    prefix_cache_entries(None, KvFormat::Mixed)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_matches_prefill_nvfp4() -> anyhow::Result<()> {
    host_cache_matches_prefill(None, KvFormat::Nvfp4)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_matches_prefill_mixed() -> anyhow::Result<()> {
    host_cache_matches_prefill(None, KvFormat::Mixed)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_round_trips_nvfp4() -> anyhow::Result<()> {
    host_cache_round_trips(None, KvFormat::Nvfp4)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn host_cache_round_trips_mixed() -> anyhow::Result<()> {
    host_cache_round_trips(None, KvFormat::Mixed)
}

/// Active L3 NVMe disk tier (`Speculator::enable_disk_cache`): verifies eviction spillover
/// from a tight RAM pool, bit-exact L3 promotion & restore, zero-write clean re-eviction,
/// content-addressed KV chunk deduplication, restart persistence, and identity discard.
#[expect(
    clippy::too_many_lines,
    reason = "exercises L3 disk spill, promotion, dedup, restart persistence, and TTL eviction"
)]
#[expect(
    clippy::similar_names,
    reason = "got_a2/got_b2 mirror sequences A and B in the test"
)]
fn disk_cache_spills_promotes_and_dedups(
    drafter: Option<&std::path::Path>,
    kv: KvFormat,
) -> anyhow::Result<()> {
    use siphon_runtime::spec::{DiskLoaded, DiskTierConfig, PrefixTier};

    let (_gpu, mut model, mut spec) = load(drafter, 2, kv)?;
    let capture = capture_tokens()?;
    let (a, a1) = (&capture[..4500], &capture[..4900]);
    let (b, b1) = (&capture[1000..5600], &capture[1000..6000]);
    // `g` shares `a`'s first 4,096 tokens (2 chunks) and adds a 3rd chunk.
    let g: Vec<u32> = capture[..4300]
        .iter()
        .chain(&capture[6000..8400])
        .copied()
        .collect();
    let g1: Vec<u32> = g.iter().chain(&capture[8400..8700]).copied().collect();

    let want_a = run(&mut model, &mut spec, a, false)?.0;
    let want_b = run(&mut model, &mut spec, b, false)?.0;
    let want_a1 = run(&mut model, &mut spec, a1, false)?.0;
    let want_b1 = run(&mut model, &mut spec, b1, false)?.0;
    let want_g1 = run(&mut model, &mut spec, &g1, false)?.0;
    let held = |prompt: &[u32]| prefix_boundary(prompt.len());

    let dir = env::temp_dir().join(format!("siphon-l3-cache-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let identity = serde_json::json!({"test": "l3 disk tier"});

    // Compute a tight host RAM pool that holds at most 1 entry of 3 chunks + local state,
    // forcing LRU eviction whenever a second distinct conversation saves.
    spec.enable_prefix_cache(&model, 1, TTL)?;
    let (probe_chunks, chunk_bytes) = spec.enable_host_cache(&model, HOST_BYTES)?;
    let _ = probe_chunks;
    // Local + rings take up to ~12 chunks under FP8/NVFP4; allow enough for 1 entry (not 2).
    let local_bytes: usize = model.local_spans(0)?.iter().map(|s| s.bytes).sum();
    let local_chunks = (local_bytes + (64 << 20)).div_ceil(chunk_bytes);
    let tight_host_bytes = (local_chunks + 4) * chunk_bytes;

    let mut cfg = DiskTierConfig::new(dir.clone(), 4 << 30);
    cfg.max_write_bytes_per_sec = 0; // no rate limit in synthetic test

    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, tight_host_bytes)?;
    let loaded = spec.enable_disk_cache(cfg.clone(), &identity)?;
    ensure!(
        matches!(loaded, DiskLoaded::Missing),
        "expected Missing, got {loaded:?}"
    );

    // Save A (2 full chunks + tail) into RAM, then B evicts A to L3 disk.
    serve_alone(&mut model, &mut spec, a)?;
    serve_alone(&mut model, &mut spec, b)?;
    let s1 = spec.disk_cache_stats().context("disk stats")?;
    println!("after B evicted A: {s1:?}");
    ensure!(
        s1.spills == 1 && s1.entries == 1,
        "expected 1 spilled entry: {s1:?}"
    );

    let promoted = |name: &str,
                    model: &mut Model,
                    spec: &mut Speculator,
                    prompt: &[u32],
                    want: &Run,
                    cached: usize|
     -> anyhow::Result<()> {
        let (got, from_cache, _) = serve_alone(model, spec, prompt)?;
        let tier = spec.last_prefix_tier();
        ensure!(
            tier == Some(PrefixTier::Disk),
            "{name} should hit L3 Disk tier, got {tier:?}"
        );
        check_run_parity(
            &format!("{name} promoted from L3 disk"),
            &got,
            want,
            from_cache,
            cached,
        )
    };

    // A again misses GPU & RAM and promotes from disk (evicting B to disk).
    promoted("A", &mut model, &mut spec, a, &want_a, held(a))?;
    // B again promotes from disk (evicting unchanged A -> 0 bytes rewritten!).
    let before = spec.disk_cache_stats().context("stats")?;
    promoted("B", &mut model, &mut spec, b, &want_b, held(b))?;
    let s2 = spec.disk_cache_stats().context("stats")?;
    println!("after B promoted (A re-evicted clean): {s2:?}");
    ensure!(
        s2.skips_clean > before.skips_clean && s2.bytes_written == before.bytes_written,
        "clean re-eviction of A should write 0 bytes: {s2:?} after {before:?}"
    );
    // Later turns prefill 401 tokens past the restored boundary (< 1,024-slot window).
    promoted("A1", &mut model, &mut spec, a1, &want_a1, held(a))?;
    promoted("B1", &mut model, &mut spec, b1, &want_b1, held(b))?;

    // G shares A's 2 full chunks + adds 1 new full chunk; B1 pushes G to disk -> dedup!
    let unique_before_g = spec.disk_cache_stats().context("stats")?.unique_chunks;
    serve_alone(&mut model, &mut spec, &g)?;
    promoted("B1 again", &mut model, &mut spec, b1, &want_b1, held(b1))?;
    let s3 = spec.disk_cache_stats().context("stats")?;
    println!("after G spilled with shared chunks: {s3:?}");
    ensure!(
        s3.unique_chunks == unique_before_g + 1,
        "G should add only 1 unique chunk (deduping A's 2): before={unique_before_g}, after={s3:?}"
    );

    // G1 promotes from disk and matches cold prefill within tight KL!
    promoted("G1", &mut model, &mut spec, &g1, &want_g1, held(&g))?;

    // Graceful shutdown flush & restart: all entries survive across restart!
    let saved = spec.save_host_cache(&model, &dir, &identity)?;
    println!("L3 shutdown saved: {saved:?}");

    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, tight_host_bytes)?;
    for slot in 0..model.slots() {
        model.reset_slot(slot)?;
    }
    let loaded = spec.enable_disk_cache(cfg.clone(), &identity)?;
    println!("L3 restart loaded: {loaded:?}");
    ensure!(
        matches!(loaded, DiskLoaded::Loaded { entries, skipped: 0, .. } if entries >= 2),
        "expected >= 2 entries loaded, got {loaded:?}"
    );
    promoted(
        "A1 after L3 restart",
        &mut model,
        &mut spec,
        a1,
        &want_a1,
        held(a1),
    )?;
    promoted(
        "B1 after L3 restart",
        &mut model,
        &mut spec,
        b1,
        &want_b1,
        held(b1),
    )?;

    // Stale-entry spill TTL: an entry idle in RAM longer than `max_spill_age` is dropped
    // on eviction with zero NVMe writes (`skips_stale >= 1`).
    let mut ttl_cfg = cfg.clone();
    ttl_cfg.max_spill_age = Duration::from_secs(1);
    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, tight_host_bytes)?;
    let _ = fs::remove_dir_all(&dir);
    spec.enable_disk_cache(ttl_cfg, &identity)?;
    serve_alone(&mut model, &mut spec, a)?;
    thread::sleep(Duration::from_millis(1200));
    serve_alone(&mut model, &mut spec, b)?;
    let stale_stats = spec.disk_cache_stats().context("stale stats")?;
    println!("after stale A evicted by B (ttl=1s): {stale_stats:?}");
    ensure!(
        stale_stats.skips_stale >= 1 && stale_stats.spills == 0 && stale_stats.bytes_written == 0,
        "stale evicted entry should skip SSD write: {stale_stats:?}"
    );

    // Different identity discards all L3 files cleanly.
    spec.save_host_cache(&model, &dir, &identity)?;
    spec.enable_prefix_cache(&model, 1, TTL)?;
    spec.enable_host_cache(&model, tight_host_bytes)?;
    let other = serde_json::json!({"test": "different model"});
    let loaded = spec.enable_disk_cache(cfg, &other)?;
    ensure!(matches!(loaded, DiskLoaded::Discarded(_)), "{loaded:?}");
    let left = fs::read_dir(&dir)?.count();
    ensure!(left == 0, "{left} files left after L3 discard");
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn disk_cache_spills_promotes_and_dedups_dflash2() -> anyhow::Result<()> {
    let Some(dir) = env::var_os("SIPHON_DFLASH2") else {
        println!("SIPHON_DFLASH2 is not set; skipped");
        return Ok(());
    };
    disk_cache_spills_promotes_and_dedups(Some(std::path::Path::new(&dir)), served()?)
}

#[test]
#[ignore = "needs the checkpoint and a GPU"]
fn disk_cache_spills_promotes_and_dedups_bundled() -> anyhow::Result<()> {
    disk_cache_spills_promotes_and_dedups(None, served()?)
}
