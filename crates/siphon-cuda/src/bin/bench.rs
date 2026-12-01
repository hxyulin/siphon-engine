//! Times greedy decode at several context lengths, or prefill at several prompt lengths.
//!
//! usage: bench <model-dir> [--contexts 0,4096,32768] [--passes N] [--steps N]
//!        [--warmup N] [--kv bf16|fp8] [--weights bf16|fp8] [--json]
//!        bench <model-dir> --prefill 512,4096,32768 [--chunk N] [--passes N]
//!        [--kv bf16|fp8] [--weights bf16|fp8] [--expert-activations bf16|quantized|fp8]
//!        [--prefill-attention auto|bf16|fp8|fp4] [--prefill-dense bf16|fp8] [--json]
//!
//! With `--prefill`, each prompt length runs once through `Model::prefill` in chunks of
//! `--chunk` rows from an empty cache, after one warmup chunk, and the time to the first
//! token is the time `prefill` takes to return the greedy next token. The prompt tokens
//! are arbitrary ids, so expert routing differs from real text. `--expert-activations
//! quantized` runs prefill's expert products on quantized activations (see
//! `ExpertActivations`). `--prefill-attention` picks global attention's products over an FP8
//! cache (see `PrefillAttention`; `auto` by default), and `--prefill-dense fp8` the dense products on the FP8
//! weight copies (with `--weights fp8`).
//!
//! For each context length the runner skips its caches to that length without computing
//! the skipped tokens, runs `--warmup` steps, then times `--steps` steps. The tokens it
//! produces are meaningless, but each step does the same work as a real one. Without
//! `--contexts`, it runs 0, 4096 and 32768, and 131072 if the cache fits in free memory.
//! `--kv fp8` stores the global-layer KV caches as E4M3 instead of BF16. `--weights fp8`
//! makes decode read FP8 copies of the attention input projections, the message gates and
//! the LM head, and `--output-projection fp8` of the output projection too (every mode
//! takes it).
//!
//! Results are comparable only on an otherwise idle GPU, so the output records the GPU
//! clocks, the processes on the GPU and the time.
//!
//! Batched decode of several sequences (`Model::step_batch`):
//!
//!        bench <model-dir> --batch 1,2,4,8 --prompt <capture> [--contexts 0,4096,32768]
//!        [--steps N] [--warmup N] [--kv bf16|fp8] [--weights bf16|fp8] [--follow]
//!
//! For each context and batch size, every sequence's caches skip to that length, and the
//! runner times `--steps` batched steps after `--warmup`, and plain steps and one-row
//! verifies for comparison, each the median step. Row r feeds the capture's tokens from
//! offset (r mod 8) / 8 + (r div 8) / 32 of its length on, so the rows route their experts
//! as different texts do.
//! It prints the time per step and the tokens per second in all and per sequence, and the
//! mean batched step. With `--follow`, the bundled draft follows row 0 as siphon-serve's
//! does: batched steps record their rows' taps, and the draft keeps row 0's and commits
//! them every 32 steps (`Speculator::keep_batched`).
//!
//! Speculative decoding, from the tokens of a capture (`--prompt`, a safetensors file
//! with a `tokens` tensor such as `reference/capture_eval.py` writes):
//!
//!        bench <model-dir> --prompt <capture> --spec K|auto [--widths 2,4,8]
//!        [--draft SPEC] [--draft-shortlist N] [--draft-context-rows N] [--shortlist FILE]
//!        [--sweep FILE] [--contexts 0,32768] [--steps N] [--weights bf16|fp8] [--kv bf16|fp8]
//!        [--drafter DIR] [--fallback] [--accept-margin M]
//!        [--temperature T [--top-p P] [--seeds N]]
//!        bench <model-dir> --prompt <capture> --verify-widths [--contexts 0,32768]
//!
//! The prompt is the capture's tokens except the last 512, which `--verify-widths` uses
//! as verify rows. A context longer than the prompt puts arbitrary token ids before it.
//! `--spec K` prefills the prompt once, then from that same state generates `--steps`
//! tokens with plain decode and with greedy speculation verifying K drafts per round,
//! and reports both rates, the rounds, tokens per round, per-position acceptance and the
//! split of a round between verify, draft and host. `--spec auto` picks each round's
//! width from the drafts' confidences (`WidthPolicy`), among `--widths` (default 1 to
//! 8), priced by verify passes of each width timed at that context first. With
//! `--fallback` it also runs plain steps when no width is expected to be faster.
//! `--temperature` samples instead of decoding greedily, as siphon-serve does, once with
//! each seed from 0 to `--seeds` (default 6) less 1, and reports each run and the medians. `--draft` takes a variant of the draft as `dspark` does: `fast` (the
//! default, the three FP8 approximations and the shortlist), `fp8` (no shortlist),
//! `exact`, or a `+`-joined set of `fp8-backbone`, `fp8-head`, `fp8-fold`, `fp8-kv` and
//! `shortlist`. The shortlist ranks tokens by `draft::counted_ranking` unless
//! `--shortlist` names a ranking file (with `fp8`, the file adds the shortlist).
//! `--drafter DIR` runs the drafter in DIR instead of the bundled draft, with the same
//! variants: Inco AI's DFlash 2 drafter (`Dflash2Weights`) or a DFlash draft with DSpark
//! heads exported by the 2DSD project (`DflashWeights`), told apart by its `config.json`.
//! `--sweep FILE` also decodes `--steps` tokens one verify row at a time with a draft
//! round of 7 at every anchor, and writes the tokens and every anchor's drafts and
//! confidences to FILE as JSON lines, one per context. The verify and the draft's
//! shared LM head read the weights `--weights` names. `--verify-widths` times one verify
//! pass of each width from 1 to 8, each keeping one row, so the next starts one position
//! later.

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    linux::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("bench needs the CUDA backend, which builds only on Linux");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
mod linux {
    use std::{
        collections::BTreeMap,
        env,
        fmt::Write as _,
        fs,
        io::{self, Write as _},
        path::{Path, PathBuf},
        process::Command,
        time::Instant,
    };

    use anyhow::{Context as _, ensure};
    use safetensors::{Dtype, SafeTensors};
    use siphon::{
        Checkpoint, TextConfig,
        memory::{self, DraftChoice, PlanInputs, Planner},
    };
    use siphon_cuda::{
        Gpu,
        draft::{DraftOptions, validate_context_rows, validate_shortlist_rows},
        kv_options::KvOptions,
        model::{
            Accept, BATCH_ROWS, DEFAULT_PREFILL_ATTENTION, DEFAULT_PREFILL_CHUNK,
            MAX_PREFILL_CHUNK, Model, MoePruning, PrefillAttention, PrefillLogits, VerifyTokens,
            recommended_prefill_chunk,
        },
        ops::{Products, attention::KvFormat, experts::ExpertActivations, spec::VERIFY_ROWS},
        spec::{DraftSource, Speculator, Width, load_draft},
        weights::{
            LmHeadFormat, Mxfp8ExpertFormat, Nvfp4ScaleFormat, OutputProjection, WeightFormat,
            Weights,
        },
    };

    /// Exact weight bytes read by one `B = 1` decode step for the loaded `weights`,
    /// `passes`, and active MoE `top_k`.
    fn active_weight_bytes(
        config: &TextConfig,
        weights: &Weights,
        passes: usize,
        top_k: usize,
    ) -> usize {
        use siphon_cuda::weights::ExpertFormat;
        let lc = &config.loop_config;
        let looped = lc.core_end - lc.core_start;
        let mut total = 0usize;
        for (visit, layer) in config.visit_layers(passes).into_iter().enumerate() {
            let w = &weights.layers[layer];
            let has_messages =
                visit >= lc.core_start + looped && visit < lc.core_start + passes * looped;
            // Attention input projections.
            if let Some(fp8) = &w.fp8 {
                total += fp8
                    .inputs
                    .iter()
                    .map(siphon_cuda::ops::linear_fp8::Fp8Matrix::bytes)
                    .sum::<usize>();
            } else if let Ok(projs) = w.attention.input_projections() {
                total += projs.iter().map(|t| t.len() * 2).sum::<usize>();
            }
            // Attention output projection.
            if let Some(o) = w.fp8.as_ref().and_then(|f| f.o.as_ref()) {
                total += o.bytes();
            } else if weights.output == OutputProjection::Mxfp8
                && let Some(o) = w.mxfp8_o.as_ref()
            {
                total += o.bytes();
            } else if let Some(o) = w.attention.o.as_ref() {
                total += o.len() * 2;
            }
            // Message gates on looped passes after the first.
            if has_messages && let Some(gates) = &w.message_gates {
                for g in gates {
                    if let Some(fp8) = &g.fp8 {
                        total += fp8
                            .iter()
                            .map(siphon_cuda::ops::linear_fp8::Fp8Matrix::bytes)
                            .sum::<usize>();
                    } else {
                        total += g.down.as_ref().map_or(0, |d| d.len() * 2)
                            + g.forget.len() * 2
                            + g.gain.len() * 2;
                    }
                }
            }
            // Router (F32).
            total += w.router.len() * 4 + w.router_bias.len() * 4;
            // Active experts (`top_k` of `n_routed_experts`).
            let e = &w.experts;
            let mut all_experts = e.w13.len() + e.w13_scale.len() + e.w2.len() + e.w2_scale.len();
            match &e.format {
                ExpertFormat::Nvfp4 {
                    w13_scale_base,
                    w2_scale_base,
                    ..
                } => {
                    all_experts += w13_scale_base
                        .as_ref()
                        .map_or(0, cudarc::driver::CudaSlice::len);
                    all_experts += w2_scale_base
                        .as_ref()
                        .map_or(0, cudarc::driver::CudaSlice::len);
                }
                ExpertFormat::Mxfp6 { w13_hi2, w2_hi2 } => {
                    all_experts += w13_hi2.len() + w2_hi2.len();
                }
                ExpertFormat::Mxfp8 => {}
            }
            total += all_experts * top_k / config.n_routed_experts;
            // Relative bias table + small norms.
            total += w.attention.rel_table.len() * 2;
        }
        // LM head.
        total += if let Some(nvfp4) = &weights.lm_head_nvfp4 {
            nvfp4.bytes()
        } else if let Some(fp8) = &weights.lm_head_fp8 {
            fp8.bytes()
        } else {
            weights.lm_head.slice().len() * 2
        };
        total
    }
    const DEFAULT_CONTEXTS: [usize; 3] = [0, 4096, 32768];
    /// Added to the defaults when the memory plan fits.
    const LONG_CONTEXT: usize = 131_072;
    const USAGE: &str = "\
usage: bench <model-dir> [--contexts 0,4096,32768] [--passes N] [--steps N] [--warmup N]
             [--kv bf16|fp8|nvfp4|nvfp4-all|nvfp4-g32|nvfp4-g32-all|mixed]
             [--weights bf16|fp8] [--output-projection bf16|fp8|mxfp8]
             [--lm-head bf16|fp8|nvfp4] [--nvfp4-scales 8bit|4bit]
             [--mxfp8-experts mxfp8|mxfp6|nvfp4] [--offload-experts N] [--json]
             [--reload-kernels] [--reload-attention <cubin>]
       bench <model-dir> --prefill 512,4096 [--chunk N] [--passes N]
             [--expert-activations bf16|quantized|fp8]
             [--prefill-attention auto|bf16|fp8|fp4] [--prefill-dense bf16|fp8] [common flags]
       bench <model-dir> --batch 1,2,4,8 --prompt <capture.safetensors> [--follow] [common flags]
       bench <model-dir> --prompt <capture.safetensors> --spec K|auto [--drafter DIR]
             [--widths 1,2,..,8] [--draft fast|fp8|exact|...] [--draft-weights auto|bf16|fp8|nvfp4|nvfp4-backbone]
             [--shortlist FILE] [--draft-shortlist N] [--draft-context-rows N]
             [--fallback] [--accept-margin M] [--spec-beta B] [--draft-temp-scale A]
             [--spec-tree] [--spec-tree-k2 N] [--spec-tree-branch auto|N] [--spec-tree-entropy H]
             [--temperature T [--top-p P] [--min-p P] [--seeds N]] [--sweep FILE] [common flags]
       bench <model-dir> --prompt <capture.safetensors> --verify-widths [common flags]
       every mode also takes [--kv-quant none|nvfp4|q4_0] [--kv-rotate]
             [--kv-quant-visits V,V,...] [--kv-recent N] [--kv-keys-per-channel]
             [--moe-top-k 1..=8] [--moe-prune 0.0..1.0] [--moe-min-k 1..=8]
             [--calibrate-prompt <capture.safetensors>] [--no-calibrate]";

    #[expect(clippy::struct_excessive_bools, reason = "command-line flags")]
    struct Args {
        model: PathBuf,
        contexts: Option<Vec<usize>>,
        passes: Option<usize>,
        steps: usize,
        warmup: usize,
        kv: KvFormat,
        weights: WeightFormat,
        lm_head: Option<LmHeadFormat>,
        output: OutputProjection,
        expert_activations: ExpertActivations,
        prefill_attention: PrefillAttention,
        prefill_dense: Products,
        nvfp4_scales: Nvfp4ScaleFormat,
        mxfp8_experts: Mxfp8ExpertFormat,
        offload_experts: usize,
        calibrate_prompt: Option<PathBuf>,
        no_calibrate: bool,
        json: bool,
        reload_kernels: bool,
        reload_attention: Option<PathBuf>,
        /// Prompt lengths to time prefill at, instead of timing decode.
        prefill: Option<Vec<usize>>,
        /// Explicit `--chunk` override, or `None` to use `recommended_prefill_chunk`.
        chunk: Option<usize>,
        /// The capture whose tokens `--spec` and `--verify-widths` use.
        prompt: Option<PathBuf>,
        /// Drafts per round for speculative decoding, or 0 for an adaptive width.
        spec: Option<usize>,
        /// The widths `--spec auto` picks from.
        widths: Vec<usize>,
        /// The draft variant, weight override (`auto|bf16|fp8|nvfp4|nvfp4-backbone`),
        /// shortlist ranking file and optional shortlist budgets.
        draft: String,
        draft_weights: String,
        shortlist: Option<PathBuf>,
        draft_shortlist: Option<usize>,
        draft_context_rows: Option<usize>,
        /// A DFlash draft's export directory, in place of the bundled draft.
        drafter: Option<PathBuf>,
        /// Where `--spec` writes the sweep, if anywhere.
        sweep: Option<PathBuf>,
        verify_widths: bool,
        /// Whether `--spec auto` falls back to plain steps.
        fallback: bool,
        /// `--spec`'s `(temperature, top_p, min_p)`, or greedy decoding.
        sampling: Option<(f32, f32, f32)>,
        /// Seeds `--spec` samples with, from 0.
        seeds: u64,
        /// Batch sizes to time batched decode at, instead of plain decode.
        batch: Option<Vec<usize>>,
        /// Whether the draft follows row 0 of the batched steps.
        follow: bool,
        /// Opt-in logit margin for speculative acceptance (`0.0` = exact lossless).
        accept_margin: f32,
        /// Opt-in beta-relaxed / maximal-coupling rejection sampling parameter (`(0, 1]`).
        spec_beta: Option<f32>,
        /// Draft temperature scale `alpha = T_draft / T_target` (default `0.85`).
        draft_temp_scale: f32,
        /// Enable 2-branch speculative tree verification (`--spec-tree`).
        spec_tree: bool,
        /// Secondary branch length for `--spec-tree` (`--spec-tree-k2`, default 2).
        spec_tree_k2: usize,
        /// Branching strategy for `--spec-tree` (`--spec-tree-branch auto|N`, default auto).
        spec_tree_branch: Option<usize>,
        /// Minimum draft entropy (nats) to branch under `--spec-tree --spec-beta` (default 0.80).
        spec_tree_entropy: f32,
        kv_options: KvOptions,
        moe_pruning: MoePruning,
    }

    fn token_counts(arg: &str, value: &str) -> anyhow::Result<Vec<usize>> {
        value
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .with_context(|| format!("{arg} takes comma-separated token counts"))
    }

    #[expect(clippy::too_many_lines, reason = "one match arm per flag")]
    fn args() -> anyhow::Result<Args> {
        let mut model = None;
        let mut contexts = None;
        let mut passes = None;
        let mut steps = 100;
        let mut warmup = 10;
        let mut kv = KvFormat::Bf16;
        let mut weights = WeightFormat::Bf16;
        let mut lm_head = None;
        let mut output = OutputProjection::default();
        let mut expert_activations = ExpertActivations::Bf16;
        let mut prefill_attention = DEFAULT_PREFILL_ATTENTION;
        let mut prefill_dense = Products::Bf16;
        let mut nvfp4_scales = Nvfp4ScaleFormat::default();
        let mut mxfp8_experts = Mxfp8ExpertFormat::default();
        let mut offload_experts = 0usize;
        let mut calibrate_prompt = None;
        let mut no_calibrate = false;
        let mut json = false;
        let mut reload_kernels = false;
        let mut reload_attention = None;
        let mut prefill = None;
        let mut chunk = None;
        let mut prompt = None;
        let mut spec = None;
        let mut widths = (1..=8).collect();
        let mut draft = "fast".to_owned();
        let mut draft_weights = "auto".to_owned();
        let mut shortlist = None;
        let mut draft_shortlist = None;
        let mut draft_context_rows = None;
        let mut drafter = None;
        let mut sweep = None;
        let mut verify_widths = false;
        let mut fallback = false;
        let mut temperature = None;
        let mut top_p = None;
        let mut min_p = None;
        let mut seeds = 6;
        let mut batch = None;
        let mut follow = false;
        let mut accept_margin = 0.0f32;
        let mut spec_beta: Option<f32> = None;
        let mut draft_temp_scale = siphon_cuda::ops::draft::DEFAULT_DRAFT_TEMP_SCALE;
        let mut spec_tree = false;
        let mut spec_tree_k2 = 2usize;
        let mut spec_tree_branch = None;
        let mut spec_tree_entropy = siphon_cuda::spec::DEFAULT_MIN_BRANCH_ENTROPY;
        let mut kv_options = KvOptions::default();
        let mut moe_top_k = None;
        let mut moe_min_k = None;
        let mut moe_prune = None;
        let mut it = env::args().skip(1);
        while let Some(arg) = it.next() {
            if kv_options.parse(&arg, &mut it)? {
                continue;
            }
            let mut value = || it.next().with_context(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "-h" | "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                "--reload-kernels" => reload_kernels = true,
                "--reload-attention" => {
                    reload_attention = Some(PathBuf::from(value()?));
                    reload_kernels = true;
                }
                "--contexts" => contexts = Some(token_counts(&arg, &value()?)?),
                "--prefill" => prefill = Some(token_counts(&arg, &value()?)?),
                "--chunk" => chunk = Some(value()?.parse()?),
                "--passes" => passes = Some(value()?.parse()?),
                "--steps" => steps = value()?.parse()?,
                "--warmup" => warmup = value()?.parse()?,
                "--kv" => kv = value()?.parse()?,
                "--weights" => weights = value()?.parse()?,
                "--lm-head" => lm_head = Some(value()?.parse()?),
                "--output-projection" => output = value()?.parse()?,
                "--expert-activations" => expert_activations = value()?.parse()?,
                "--prefill-attention" => prefill_attention = value()?.parse()?,
                "--prefill-dense" => prefill_dense = value()?.parse()?,
                "--nvfp4-scales" => nvfp4_scales = value()?.parse()?,
                "--mxfp8-experts" => mxfp8_experts = value()?.parse()?,
                "--offload-experts" => offload_experts = value()?.parse()?,
                "--calibrate-prompt" => calibrate_prompt = Some(PathBuf::from(value()?)),
                "--no-calibrate" => no_calibrate = true,
                "--json" => json = true,
                "--prompt" => prompt = Some(PathBuf::from(value()?)),
                "--spec" => {
                    let v = value()?;
                    spec = Some(if v == "auto" { 0 } else { v.parse()? });
                }
                "--widths" => widths = token_counts(&arg, &value()?)?,
                "--draft" => draft = value()?,
                "--draft-weights" => {
                    draft_weights = value()?;
                    ensure!(
                        ["auto", "bf16", "fp8", "nvfp4", "nvfp4-backbone"]
                            .contains(&draft_weights.as_str()),
                        "--draft-weights takes auto, bf16, fp8, nvfp4 or nvfp4-backbone"
                    );
                }
                "--shortlist" => shortlist = Some(PathBuf::from(value()?)),
                "--draft-shortlist" => {
                    draft_shortlist = Some(validate_shortlist_rows(value()?.parse()?)?);
                }
                "--draft-context-rows" => {
                    draft_context_rows = Some(validate_context_rows(value()?.parse()?)?);
                }
                "--drafter" => drafter = Some(PathBuf::from(value()?)),
                "--sweep" => sweep = Some(PathBuf::from(value()?)),
                "--verify-widths" => verify_widths = true,
                "--fallback" => fallback = true,
                "--temperature" => temperature = Some(value()?.parse()?),
                "--top-p" => top_p = Some(value()?.parse()?),
                "--min-p" => min_p = Some(value()?.parse()?),
                "--seeds" => seeds = value()?.parse()?,
                "--batch" => batch = Some(token_counts(&arg, &value()?)?),
                "--follow" => follow = true,
                "--moe-top-k" => moe_top_k = Some(value()?.parse()?),
                "--moe-min-k" => moe_min_k = Some(value()?.parse()?),
                "--moe-prune" => moe_prune = Some(value()?.parse()?),
                "--accept-margin" => accept_margin = value()?.parse()?,
                "--spec-beta" => spec_beta = Some(value()?.parse()?),
                "--draft-temp-scale" => draft_temp_scale = value()?.parse()?,
                "--spec-tree" => spec_tree = true,
                "--spec-tree-k2" => spec_tree_k2 = value()?.parse()?,
                "--spec-tree-branch" => {
                    let v = value()?;
                    spec_tree_branch = if v == "auto" { None } else { Some(v.parse()?) };
                }
                "--spec-tree-entropy" => spec_tree_entropy = value()?.parse()?,
                _ if arg.starts_with("--") => anyhow::bail!("unknown flag {arg}\n{USAGE}"),
                _ => {
                    ensure!(model.is_none(), "{USAGE}");
                    model = Some(PathBuf::from(arg));
                }
            }
        }
        ensure!(
            !reload_kernels
                || (prefill.is_none() && batch.is_none() && spec.is_none() && !verify_widths),
            "kernel reload requires the single-sequence decode benchmark"
        );
        ensure!(steps > 0, "--steps must be positive");
        ensure!(seeds > 0, "--seeds must be positive");
        ensure!(
            accept_margin.is_finite() && accept_margin >= 0.0,
            "--accept-margin must be finite and non-negative"
        );
        if let Some(b) = spec_beta {
            ensure!(
                b.is_finite() && b > 0.0 && b <= 1.0,
                "--spec-beta must be in (0, 1]"
            );
            ensure!(
                accept_margin == 0.0,
                "--spec-beta and --accept-margin cannot both be enabled"
            );
        }
        ensure!(
            draft_temp_scale.is_finite() && draft_temp_scale > 0.0,
            "--draft-temp-scale must be finite and positive"
        );
        ensure!(
            temperature.is_some() || (top_p.is_none() && min_p.is_none()),
            "--top-p and --min-p need --temperature"
        );
        ensure!(
            chunk.is_none_or(|c| (1..=MAX_PREFILL_CHUNK).contains(&c)),
            "--chunk takes 1 to {MAX_PREFILL_CHUNK} rows"
        );
        ensure!(
            prefill.as_ref().is_none_or(|p| p.iter().all(|&n| n > 0)),
            "--prefill lengths must be positive"
        );
        let default_pruning = MoePruning::default();
        let top_k = moe_top_k.unwrap_or(default_pruning.top_k);
        let moe_pruning = MoePruning {
            top_k,
            min_k: moe_min_k.unwrap_or_else(|| default_pruning.min_k.min(top_k)),
            threshold: moe_prune.unwrap_or(default_pruning.threshold),
        };
        moe_pruning.validate()?;
        Ok(Args {
            model: model.context(USAGE)?,
            contexts,
            passes,
            steps,
            warmup,
            kv,
            weights,
            lm_head,
            output,
            expert_activations,
            prefill_attention,
            prefill_dense,
            nvfp4_scales,
            mxfp8_experts,
            offload_experts,
            calibrate_prompt,
            no_calibrate,
            json,
            reload_kernels,
            reload_attention,
            prefill,
            chunk,
            prompt,
            spec,
            widths,
            draft,
            draft_weights,
            shortlist,
            draft_shortlist,
            draft_context_rows,
            drafter,
            sweep,
            verify_widths,
            fallback,
            sampling: temperature.map(|t| (t, top_p.unwrap_or(1.0), min_p.unwrap_or(0.0))),
            seeds,
            batch,
            follow,
            accept_margin,
            spec_beta,
            draft_temp_scale,
            spec_tree,
            spec_tree_k2,
            spec_tree_branch,
            spec_tree_entropy,
            kv_options,
            moe_pruning,
        })
    }

    /// A snapshot of the GPU from `nvidia-smi`.
    struct GpuState {
        timestamp: String,
        name: String,
        driver: String,
        sm_mhz: String,
        mem_mhz: String,
        max_sm_mhz: String,
        max_mem_mhz: String,
        temperature_c: String,
        power_w: String,
        /// `pid:MiB` for every compute process, this one included.
        processes: Vec<String>,
    }

    fn nvidia_smi(args: &[&str]) -> anyhow::Result<String> {
        let out = Command::new("nvidia-smi")
            .args(args)
            .output()
            .context("running nvidia-smi")?;
        ensure!(out.status.success(), "nvidia-smi {args:?} failed");
        Ok(String::from_utf8(out.stdout)?)
    }

    fn gpu_state() -> anyhow::Result<GpuState> {
        let fields = "timestamp,name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,\
                      clocks.max.mem,temperature.gpu,power.draw";
        let line = nvidia_smi(&[
            "--id=0",
            &format!("--query-gpu={fields}"),
            "--format=csv,noheader,nounits",
        ])?;
        let v: Vec<String> = line.trim().split(", ").map(str::to_owned).collect();
        let [
            timestamp,
            name,
            driver,
            sm,
            mem,
            max_sm,
            max_mem,
            temp,
            power,
        ] = <[String; 9]>::try_from(v)
            .ok()
            .with_context(|| format!("unexpected nvidia-smi output: {line}"))?;
        let processes = nvidia_smi(&[
            "--id=0",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])?
        .lines()
        .map(|l| l.replace(", ", ":"))
        .collect();
        Ok(GpuState {
            timestamp,
            name,
            driver,
            sm_mhz: sm,
            mem_mhz: mem,
            max_sm_mhz: max_sm,
            max_mem_mhz: max_mem,
            temperature_c: temp,
            power_w: power,
            processes,
        })
    }

    struct Row {
        context: usize,
        /// Seconds per step, in run order.
        steps: Vec<f64>,
        /// Seconds between the synchronized ends of the timed run.
        total: f64,
        kv_bytes: f64,
        /// Weight bytes one step reads.
        weight_bytes: f64,
        /// Device theoretical peak DRAM bandwidth in bytes/second.
        peak_bandwidth: f64,
        /// Clocks read right after the timed run, while the GPU is still at speed.
        sm_mhz: String,
        mem_mhz: String,
    }

    impl Row {
        fn mean(&self) -> f64 {
            self.total / self.steps.len() as f64
        }

        /// The `p`th percentile of the step times, nearest rank.
        fn percentile(&self, p: usize) -> f64 {
            let mut sorted = self.steps.clone();
            sorted.sort_by(f64::total_cmp);
            let rank = (p * sorted.len()).div_ceil(100);
            sorted[rank.clamp(1, sorted.len()) - 1]
        }

        fn weight_fraction(&self) -> f64 {
            self.weight_bytes / self.mean() / self.peak_bandwidth
        }

        fn total_fraction(&self) -> f64 {
            (self.weight_bytes + self.kv_bytes) / self.mean() / self.peak_bandwidth
        }
    }

    /// One timed prefill.
    struct PrefillRow {
        tokens: usize,
        seconds: f64,
        sm_mhz: String,
        mem_mhz: String,
    }

    /// Times `Model::prefill` at each length in `lengths`.
    /// Loads the model for `bench_prefill` with the formats and prefill products of `args`.
    fn prefill_model(
        args: &Args,
        gpu: &Gpu,
        config: TextConfig,
        passes: usize,
        capacity: usize,
    ) -> anyhow::Result<Model> {
        eprintln!("loading weights");
        let checkpoint = Checkpoint::open(&args.model)?;
        let weights = Weights::load_with_options(
            &checkpoint,
            &config,
            gpu,
            siphon_cuda::weights::LoadOptions {
                weights: args.weights,
                output: args.output,
                lm_head: args.lm_head,
                prefill_dense_fp8: args.prefill_dense == Products::Fp8,
                nvfp4_scales: args.nvfp4_scales,
                mxfp8_experts: args.mxfp8_experts,
                offload_experts: args.offload_experts,
            },
        )?;
        let mut model = Model::with_formats(
            gpu,
            config,
            weights,
            passes,
            capacity,
            args.kv,
            args.weights,
        )?;
        args.kv_options.apply(&mut model)?;
        model.set_moe_pruning(args.moe_pruning)?;
        model.set_expert_activations(args.expert_activations)?;
        model.set_prefill_attention(args.prefill_attention)?;
        model.set_prefill_dense(args.prefill_dense)?;
        Ok(model)
    }

    fn pruning_suffix(pruning: MoePruning) -> String {
        if pruning.is_active() {
            format!(", moe pruning ({pruning})")
        } else {
            String::new()
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs prefill benchmark and formats output"
    )]
    fn bench_prefill(args: &Args, lengths: &[usize]) -> anyhow::Result<()> {
        let config = TextConfig::load(&args.model)?;
        let passes = args.passes.unwrap_or(config.loop_config.num_passes);
        let vocab = u32::try_from(config.unpadded_vocab_size)?;
        let gpu = Gpu::new(0)?;
        let before = gpu_state()?;
        let chunk_for = |tokens: usize| {
            args.chunk
                .unwrap_or_else(|| recommended_prefill_chunk(tokens))
        };
        let max_chunk = lengths
            .iter()
            .copied()
            .map(chunk_for)
            .max()
            .unwrap_or(DEFAULT_PREFILL_CHUNK);
        let longest = lengths.iter().copied().max().unwrap_or(0).max(max_chunk);
        let mut model = prefill_model(args, &gpu, config, passes, longest)?;
        // Arbitrary ids spread over the vocabulary.
        let prompt: Vec<u32> = (0..longest as u32)
            .map(|i| (i.wrapping_mul(7919) + 13) % vocab)
            .collect();

        // One chunk first, which allocates the prefill buffers at the largest chunk size.
        model.prefill(&prompt[..max_chunk], max_chunk, PrefillLogits::Last)?;
        let mut rows = Vec::new();
        for &tokens in lengths {
            let chunk = chunk_for(tokens);
            model.reset()?;
            gpu.stream().synchronize()?;
            let start = Instant::now();
            model.prefill(&prompt[..tokens], chunk, PrefillLogits::Last)?;
            let seconds = start.elapsed().as_secs_f64();
            let after = gpu_state()?;
            rows.push(PrefillRow {
                tokens,
                seconds,
                sm_mhz: after.sm_mhz,
                mem_mhz: after.mem_mhz,
            });
            if !args.json {
                eprintln!("prefill {tokens} done (chunk {chunk})");
            }
        }

        if args.json {
            let processes: Vec<String> = before.processes.iter().map(|p| quote(p)).collect();
            let rows: Vec<String> = rows
                .iter()
                .map(|r| {
                    format!(
                        "{{\"tokens\":{},\"chunk\":{},\"ttft_ms\":{:.2},\"tok_per_s\":{:.1},\"sm_mhz\":{},\
                         \"mem_mhz\":{}}}",
                        r.tokens,
                        chunk_for(r.tokens),
                        r.seconds * 1e3,
                        r.tokens as f64 / r.seconds,
                        quote(&r.sm_mhz),
                        quote(&r.mem_mhz),
                    )
                })
                .collect();
            println!(
                "{{\"timestamp\":{},\"gpu\":{},\"driver\":{},\"processes_before_load\":[{}],\
                 \"passes\":{passes},\"kv\":{},\"expert_activations\":{},\
                 \"prefill_attention\":{},\"prefill_dense\":{},\"chunk\":{},\
                 \"moe_top_k\":{},\"moe_min_k\":{},\"moe_prune\":{},\"rows\":[{}]}}",
                quote(&before.timestamp),
                quote(&before.name),
                quote(&before.driver),
                processes.join(","),
                quote(&args.kv.to_string()),
                quote(&args.expert_activations.to_string()),
                quote(&args.prefill_attention.to_string()),
                quote(&args.prefill_dense.to_string()),
                max_chunk,
                args.moe_pruning.top_k,
                args.moe_pruning.min_k,
                args.moe_pruning.threshold,
                rows.join(","),
            );
        } else {
            println!(
                "{} | {} | driver {} | max clocks SM {} MHz, memory {} MHz | compute processes \
                 before load: {}",
                before.timestamp,
                before.name,
                before.driver,
                before.max_sm_mhz,
                before.max_mem_mhz,
                if before.processes.is_empty() {
                    "none".to_owned()
                } else {
                    before.processes.join(" ")
                },
            );
            println!(
                "passes {passes}, {} global KV cache, prefill chunks of {}{}\n\n\
                 | prompt tokens | time to first token ms | prefill tok/s | SM MHz | mem MHz |\n\
                 |---:|---:|---:|---:|---:|",
                args.kv,
                max_chunk,
                pruning_suffix(args.moe_pruning),
            );
            for r in &rows {
                println!(
                    "| {} | {:.1} | {:.1} | {} | {} |",
                    r.tokens,
                    r.seconds * 1e3,
                    r.tokens as f64 / r.seconds,
                    r.sm_mhz,
                    r.mem_mhz,
                );
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_lines, reason = "top-level benchmark entry point")]
    pub fn main() -> anyhow::Result<()> {
        let mut args = args()?;
        if let Some(lengths) = args.prefill.take() {
            return bench_prefill(&args, &lengths);
        }
        if args.spec.is_some() || args.verify_widths {
            return speculation::run(&args);
        }
        if let Some(sizes) = args.batch.take() {
            return bench_batch(&args, &sizes);
        }
        let config = TextConfig::load(&args.model)?;
        let passes = args.passes.unwrap_or(config.loop_config.num_passes);
        // Keys and values every global visit reads per position.
        let kv_dims = config.num_key_value_heads * config.head_dim;
        let kv_bytes_per_token: usize = config
            .cache_formats(passes, args.kv)
            .iter()
            .flatten()
            .map(|f| 2 * f.row_bytes(kv_dims))
            .sum();
        let tail = args.warmup + args.steps;

        let gpu = Gpu::new(0)?;
        let (free, _) = gpu.context().mem_get_info()?;
        let before = gpu_state()?;
        let checkpoint = Checkpoint::open(&args.model)?;
        let planner = Planner::new(&PlanInputs {
            config: &config,
            checkpoint: &checkpoint,
            weights: args.weights,
            output: args.output,
            lm_head: args.lm_head,
            prefill_dense_fp8: args.prefill_dense == Products::Fp8,
            block_scaled_mma: siphon_cuda::BLOCK_SCALED_MMA,
            nvfp4_scales: args.nvfp4_scales,
            mxfp8_experts: args.mxfp8_experts,
            offload_experts: args.offload_experts,
            kv: args.kv,
            draft: DraftChoice::None,
            prefill_chunk: 0,
            streams: 1,
            pooled: false,
            prefix_entries: 0,
            sms: gpu.sms()?,
            vision: None,
        })?;
        let contexts = args
            .contexts
            .take()
            .unwrap_or_else(|| default_contexts(&planner, free, tail));
        eprintln!("loading weights");
        let weights = Weights::load_with_options(
            &checkpoint,
            &config,
            &gpu,
            siphon_cuda::weights::LoadOptions {
                weights: args.weights,
                output: args.output,
                lm_head: args.lm_head,
                prefill_dense_fp8: args.prefill_dense == Products::Fp8,
                nvfp4_scales: args.nvfp4_scales,
                mxfp8_experts: args.mxfp8_experts,
                offload_experts: args.offload_experts,
            },
        )?;
        let weight_bytes =
            active_weight_bytes(&config, &weights, passes, args.moe_pruning.top_k) as f64;
        let sliding_visits = config
            .visit_layers(passes)
            .into_iter()
            .filter(|&l| config.is_sliding(l))
            .count();
        let sliding_row_bytes = 2 * args.kv.sliding_format().row_bytes(kv_dims);
        let sliding_window = config.sliding_window_size;
        let capacity = contexts
            .iter()
            .max()
            .copied()
            .unwrap_or(0)
            .saturating_add(tail)
            .max(if args.calibrate_prompt.is_some() {
                512
            } else {
                0
            });
        let mut model = Model::with_formats(
            &gpu,
            config,
            weights,
            passes,
            capacity,
            args.kv,
            args.weights,
        )?;
        args.kv_options.apply(&mut model)?;
        model.set_moe_pruning(args.moe_pruning)?;
        maybe_calibrate(&mut model, &args, None)?;

        let run = |model: &mut Model| -> anyhow::Result<()> {
            let mut rows = Vec::new();
            let mut token = 1;
            for &context in &contexts {
                if args.reload_kernels {
                    model.reset()?;
                    token = 1;
                }
                model.skip_to_for_benchmark(context)?;
                for _ in 0..args.warmup {
                    token = model.step(token, None)?;
                }
                let mut steps = Vec::with_capacity(args.steps);
                gpu.stream().synchronize()?;
                let start = Instant::now();
                for _ in 0..args.steps {
                    let t = Instant::now();
                    token = model.step(token, None)?;
                    steps.push(t.elapsed().as_secs_f64());
                }
                gpu.stream().synchronize()?;
                let total = start.elapsed().as_secs_f64();
                let after = gpu_state()?;
                // Mean context over the timed steps (global caches + active sliding-window rings).
                let mean_context = context + args.warmup + args.steps / 2;
                let ring_bytes =
                    sliding_visits * mean_context.min(sliding_window) * sliding_row_bytes;
                rows.push(Row {
                    context,
                    steps,
                    total,
                    kv_bytes: (mean_context * kv_bytes_per_token + ring_bytes) as f64,
                    weight_bytes,
                    peak_bandwidth: gpu.dram_bandwidth_bytes_per_sec()?,
                    sm_mhz: after.sm_mhz,
                    mem_mhz: after.mem_mhz,
                });
                if args.reload_kernels {
                    eprintln!("context {context}: final token {token}");
                }
                if !args.json {
                    eprintln!("context {context} done");
                }
            }

            if args.json {
                println!("{}", json(&before, passes, &args, &rows));
            } else {
                print!("{}", markdown(&before, passes, &args, &rows));
            }
            io::stdout().flush()?;
            Ok(())
        };
        run(&mut model)?;
        if args.reload_kernels {
            kernel_session(&mut model, args.reload_attention.as_deref(), run)?;
        }
        Ok(())
    }

    fn kernel_session(
        model: &mut Model,
        attention_path: Option<&Path>,
        run: impl Fn(&mut Model) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let mut replacements = BTreeMap::new();
        eprintln!("kernel reload commands: reload <module> <cubin>, run, quit");
        for command in io::stdin().lines() {
            let command = command?;
            match command.trim() {
                "run" => run(model)?,
                "quit" => break,
                "" => {}
                command => {
                    let replacement = if command == "reload" {
                        attention_path.map(|path| ("attention_decode", path))
                    } else {
                        command.strip_prefix("reload ").and_then(|args| {
                            let (name, path) = args.trim_start().split_once(char::is_whitespace)?;
                            Some((name, Path::new(path.trim_start())))
                        })
                    };
                    let Some((name, path)) = replacement else {
                        eprintln!("use reload <module> <cubin>, run, or quit");
                        continue;
                    };
                    let start = Instant::now();
                    match replace_cubin(model, &mut replacements, name, path) {
                        Ok(()) => {
                            eprintln!(
                                "reloaded {name} from {} in {:.2} ms",
                                path.display(),
                                start.elapsed().as_secs_f64() * 1000.0
                            );
                            run(model)?;
                        }
                        Err(error) => eprintln!("kernel reload failed: {error:#}"),
                    }
                }
            }
        }
        Ok(())
    }

    fn replace_cubin(
        model: &mut Model,
        replacements: &mut BTreeMap<String, Vec<u8>>,
        name: &str,
        path: &Path,
    ) -> anyhow::Result<()> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let previous = replacements.insert(name.to_owned(), bytes);
        // SAFETY: this development mode takes trusted cubins built for the current
        // launcher and CUDA configuration. The replay resets sequence state.
        if let Err(error) = unsafe { model.reload_kernels(replacements) } {
            if let Some(bytes) = previous {
                replacements.insert(name.to_owned(), bytes);
            } else {
                replacements.remove(name);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Calibrates hot/cold expert placement on split-offloaded layers using up to 512 tokens
    /// from `--calibrate-prompt` (if supplied) or `fallback_tokens`.
    fn maybe_calibrate(
        model: &mut Model,
        args: &Args,
        fallback_tokens: Option<&[u32]>,
    ) -> anyhow::Result<()> {
        if args.no_calibrate || !model.has_split_offloaded_experts() {
            return Ok(());
        }
        let owned;
        let cal: &[u32] = if let Some(path) = args.calibrate_prompt.as_deref() {
            owned = tokens(path)?;
            &owned[..owned.len().min(512)]
        } else if let Some(toks) = fallback_tokens {
            &toks[..toks.len().min(512)]
        } else {
            return Ok(());
        };
        if cal.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let promoted =
            model.calibrate_offloaded_experts(cal, cal.len().min(DEFAULT_PREFILL_CHUNK))?;
        if !args.json {
            eprintln!(
                "calibrated offloaded experts on {} tokens: promoted {promoted} experts in {:.2} s",
                cal.len(),
                started.elapsed().as_secs_f64(),
            );
        }
        Ok(())
    }

    /// The tokens of a capture, a safetensors file with an I32 `tokens` tensor.
    fn tokens(path: &std::path::Path) -> anyhow::Result<Vec<u32>> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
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

    /// The median of `times`.
    fn median(times: &mut [f64]) -> f64 {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    /// `--batch`: batched steps of each size at each context, against a plain step and a
    /// one-row verify there. Row r feeds the capture's tokens from offset
    /// (r mod 8) / 8 + (r div 8) / 32 of its length on, whatever the model predicts, so
    /// that the rows route as different texts do.
    #[expect(clippy::too_many_lines, reason = "one table of runs")]
    fn bench_batch(args: &Args, sizes: &[usize]) -> anyhow::Result<()> {
        let largest = sizes.iter().max().copied().unwrap_or(1);
        ensure!(
            sizes.iter().all(|s| (1..=BATCH_ROWS).contains(s)),
            "--batch takes sizes of 1 to {BATCH_ROWS}"
        );
        let text = tokens(args.prompt.as_deref().context("--batch needs --prompt")?)?;
        ensure!(text.len() >= 8 * 64, "the capture is too short");
        let token = |row: usize, step: usize| {
            let offset = row % 8 * text.len() / 8
                + (row / 8) % 4 * text.len() / 32
                + row / 32 * text.len() / 64;
            text[(offset + step) % text.len()]
        };
        let config = TextConfig::load(&args.model)?;
        let passes = args.passes.unwrap_or(config.loop_config.num_passes);
        let contexts = args.contexts.clone().unwrap_or(DEFAULT_CONTEXTS.to_vec());
        let tail = args.warmup + args.steps + 2;
        let gpu = Gpu::new(0)?;
        let before = gpu_state()?;
        let checkpoint = Checkpoint::open(&args.model)?;
        eprintln!("loading weights");
        let weights = Weights::load_with_options(
            &checkpoint,
            &config,
            &gpu,
            siphon_cuda::weights::LoadOptions {
                weights: args.weights,
                output: args.output,
                lm_head: args.lm_head,
                prefill_dense_fp8: args.prefill_dense == Products::Fp8,
                nvfp4_scales: args.nvfp4_scales,
                mxfp8_experts: args.mxfp8_experts,
                offload_experts: args.offload_experts,
            },
        )?;
        let capacity = (contexts.iter().max().copied().unwrap_or(0) + tail).max(512);
        let mut model = Model::with_formats(
            &gpu,
            config,
            weights,
            passes,
            capacity,
            args.kv,
            args.weights,
        )?;
        args.kv_options.apply(&mut model)?;
        model.set_prefill_dense(args.prefill_dense)?;
        model.set_moe_pruning(args.moe_pruning)?;
        model.set_accept_margin(args.accept_margin)?;
        maybe_calibrate(&mut model, args, Some(&text))?;
        model.add_slots(largest - 1)?;
        let mut speculator = if args.follow {
            let mut options = DraftOptions::fast()
                .with_shortlist_budget(args.draft_shortlist, args.draft_context_rows)?;
            options.apply_draft_weights(&args.draft_weights)?;
            let draft = load_draft(
                &mut model,
                &checkpoint,
                DraftSource::Bundled,
                capacity,
                &options,
            )?;
            model.set_batch_taps(true);
            Some(Speculator::with_draft(
                &model,
                draft,
                Width::Fixed(VERIFY_ROWS - 1),
            )?)
        } else {
            None
        };
        println!(
            "{} on {}, driver {}, SM {}/{} MHz, {} passes, {:?} weights, {:?} KV cache, {} steps{}",
            before.timestamp,
            before.name,
            before.driver,
            before.sm_mhz,
            before.max_sm_mhz,
            passes,
            args.weights,
            args.kv,
            args.steps,
            if args.follow {
                ", the draft follows row 0"
            } else {
                ""
            }
        );
        println!();
        println!(
            "| Context | Plain step ms | One-row verify ms | Streams | Batched step ms | Mean ms | tok/s in all | tok/s per stream |"
        );
        println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        let total = args.warmup + args.steps;
        for &context in &contexts {
            // Plain steps and one-row verifies of row 0's tokens, the median of each.
            model.skip_to_for_benchmark(context)?;
            let mut plain = Vec::with_capacity(total);
            for i in 0..total {
                let t = Instant::now();
                model.step(token(0, i), None)?;
                plain.push(t.elapsed().as_secs_f64());
            }
            model.skip_to_for_benchmark(context)?;
            let mut verify = Vec::with_capacity(total);
            for i in 0..total {
                let t = Instant::now();
                model.verify(VerifyTokens::Host(&[token(0, i)]), Accept::Rows(1))?;
                verify.push(t.elapsed().as_secs_f64());
            }
            let plain = median(&mut plain[args.warmup..]);
            let verify = median(&mut verify[args.warmup..]);
            for &size in sizes {
                for slot in 0..size {
                    model.skip_slot_to_for_benchmark(slot, context)?;
                }
                if let Some(s) = speculator.as_mut() {
                    s.skip_to_for_benchmark(context)?;
                    s.follow(&model);
                }
                let mut times = Vec::with_capacity(total);
                for i in 0..total {
                    let rows: Vec<(usize, u32)> = (0..size).map(|r| (r, token(r, i))).collect();
                    let t = Instant::now();
                    let next = model.step_batch(&rows)?;
                    // The kept taps and the commits run before the next step, inside its
                    // time.
                    if let Some(s) = speculator.as_mut() {
                        s.keep_batched(&model, 0, next[0])?;
                    }
                    times.push(t.elapsed().as_secs_f64());
                }
                gpu.stream().synchronize()?;
                let kept = &mut times[args.warmup..];
                let mean = kept.iter().sum::<f64>() / kept.len() as f64;
                let per_step = median(kept);
                println!(
                    "| {context} | {:.3} | {:.3} | {size} | {:.3} | {:.3} | {:.0} | {:.0} |",
                    plain * 1e3,
                    verify * 1e3,
                    per_step * 1e3,
                    mean * 1e3,
                    size as f64 / per_step,
                    1.0 / per_step
                );
            }
        }
        Ok(())
    }

    /// [`DEFAULT_CONTEXTS`], and [`LONG_CONTEXT`] if its plan, with `tail` more positions,
    /// fits `free` bytes.
    fn default_contexts(planner: &Planner, free: usize, tail: usize) -> Vec<usize> {
        let mut contexts = DEFAULT_CONTEXTS.to_vec();
        let plan = planner.plan(LONG_CONTEXT + tail);
        if plan.total() <= memory::budget(free, None, memory::DEFAULT_MARGIN) {
            contexts.push(LONG_CONTEXT);
        } else {
            eprintln!(
                "skipping context {LONG_CONTEXT}: it needs {plan}; {} GiB free",
                memory::gib(free)
            );
        }
        contexts
    }

    fn markdown(gpu: &GpuState, passes: usize, args: &Args, rows: &[Row]) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "{} | {} | driver {} | max clocks SM {} MHz, memory {} MHz | {} C, {} W before load | \
             compute processes before load: {}",
            gpu.timestamp,
            gpu.name,
            gpu.driver,
            gpu.max_sm_mhz,
            gpu.max_mem_mhz,
            gpu.temperature_c,
            gpu.power_w,
            if gpu.processes.is_empty() {
                "none".to_owned()
            } else {
                gpu.processes.join(" ")
            },
        );
        let _ = writeln!(
            s,
            "passes {passes}, {} global KV cache, {} dense weights, {} warmup steps, {} timed \
             steps{}\n",
            args.kv,
            args.weights,
            args.warmup,
            args.steps,
            pruning_suffix(args.moe_pruning),
        );
        let _ = writeln!(
            s,
            "| context | mean ms | median ms | p90 ms | tok/s | weight BW | weight+KV BW | \
             SM MHz | mem MHz |"
        );
        let _ = writeln!(s, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for r in rows {
            let _ = writeln!(
                s,
                "| {} | {:.3} | {:.3} | {:.3} | {:.1} | {:.1}% | {:.1}% | {} | {} |",
                r.context,
                r.mean() * 1e3,
                r.percentile(50) * 1e3,
                r.percentile(90) * 1e3,
                1.0 / r.mean(),
                r.weight_fraction() * 100.0,
                r.total_fraction() * 100.0,
                r.sm_mhz,
                r.mem_mhz,
            );
        }
        s
    }

    fn quote(s: &str) -> String {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    }

    fn json(gpu: &GpuState, passes: usize, args: &Args, rows: &[Row]) -> String {
        let processes: Vec<String> = gpu.processes.iter().map(|p| quote(p)).collect();
        let rows: Vec<String> = rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"context\":{},\"mean_ms\":{:.4},\"median_ms\":{:.4},\"p90_ms\":{:.4},\
                     \"tok_per_s\":{:.2},\"weight_bw_fraction\":{:.4},\
                     \"weight_kv_bw_fraction\":{:.4},\"sm_mhz\":{},\"mem_mhz\":{}}}",
                    r.context,
                    r.mean() * 1e3,
                    r.percentile(50) * 1e3,
                    r.percentile(90) * 1e3,
                    1.0 / r.mean(),
                    r.weight_fraction(),
                    r.total_fraction(),
                    quote(&r.sm_mhz),
                    quote(&r.mem_mhz),
                )
            })
            .collect();
        format!(
            "{{\"timestamp\":{},\"gpu\":{},\"driver\":{},\"max_sm_mhz\":{},\"max_mem_mhz\":{},\
             \"temperature_c_before_load\":{},\"power_w_before_load\":{},\"processes_before_load\":[{}],\
             \"passes\":{passes},\"kv\":{},\"weights\":{},\"warmup\":{},\"steps\":{},\
             \"moe_top_k\":{},\"moe_min_k\":{},\"moe_prune\":{},\"rows\":[{}]}}",
            quote(&gpu.timestamp),
            quote(&gpu.name),
            quote(&gpu.driver),
            quote(&gpu.max_sm_mhz),
            quote(&gpu.max_mem_mhz),
            quote(&gpu.temperature_c),
            quote(&gpu.power_w),
            processes.join(","),
            quote(&args.kv.to_string()),
            quote(&args.weights.to_string()),
            args.warmup,
            args.steps,
            args.moe_pruning.top_k,
            args.moe_pruning.min_k,
            args.moe_pruning.threshold,
            rows.join(","),
        )
    }

    /// `--spec` and `--verify-widths`.
    mod speculation {
        use std::{fmt::Write as _, fs, time::Instant};

        use anyhow::{Context as _, ensure};
        use siphon::{Checkpoint, TextConfig};
        use siphon_cuda::{
            Gpu,
            draft::{DraftOptions, read_ranking},
            model::{DEFAULT_PREFILL_CHUNK, Model, Sampling, SavedState},
            ops::spec::VERIFY_ROWS,
            spec::{
                BranchStrategy, DraftSource, Drafts, SpecTreeConfig, Speculator, SweepRow, Width,
                WidthPolicy, load_draft, price, verify_times,
            },
            weights::{WeightFormat, Weights},
        };

        use super::{Args, gpu_state, tokens};

        /// Tokens at the end of the capture kept out of the prompt, for verify rows.
        const RESERVED: usize = 512;
        /// Default tokens generated per context.
        const DEFAULT_STEPS: usize = 256;
        /// Timed verify passes per width.
        const VERIFY_REPEATS: usize = 40;
        /// Bytes the byte model of a verify uses: dense weights in BF16 or with
        /// `--weights fp8` (the attention projections and LM head as E4M3 values and
        /// scales), and one expert's `w13` and `w2` with scales in NVFP4 (44 visits) and
        /// MXFP8 (4 visits).
        const DENSE_BYTES: f64 = 3.62e9;
        const DENSE_FP8_BYTES: f64 = 1.87e9;
        const NVFP4_EXPERT: f64 = 4.48e6;
        const MXFP8_EXPERT: f64 = 8.21e6;
        /// DRAM bandwidth times plain decode's efficiency, as the design's cost model.
        const EFFECTIVE_BANDWIDTH: f64 = 1.70e12 * 0.84;

        /// The prompt for `context`: arbitrary ids, then `text`, `context` tokens in all, or
        /// `text` alone when it is longer.
        fn prompt(text: &[u32], context: usize, vocab: u32) -> Vec<u32> {
            let filler = context.saturating_sub(text.len());
            (0..filler as u32)
                .map(|i| (i.wrapping_mul(7919) + 13) % vocab)
                .chain(text.iter().copied())
                .collect()
        }

        /// The design's byte model of a verify of `m` rows: dense weights once and each
        /// distinct expert once per visit, with `8 m^0.6` distinct experts per visit.
        fn modeled_ms(m: usize, weights: WeightFormat) -> f64 {
            let distinct = 8.0 * (m as f64).powf(0.6);
            let dense = match weights {
                WeightFormat::Bf16 => DENSE_BYTES,
                WeightFormat::Fp8 => DENSE_FP8_BYTES,
            };
            let bytes = dense + distinct * (44.0 * NVFP4_EXPERT + 4.0 * MXFP8_EXPERT);
            bytes / EFFECTIVE_BANDWIDTH * 1e3
        }

        #[expect(
            clippy::too_many_lines,
            reason = "speculative benchmark setup and dispatch"
        )]
        pub fn run(args: &Args) -> anyhow::Result<()> {
            let path = args
                .prompt
                .as_ref()
                .context("--spec and --verify-widths need --prompt")?;
            let all = tokens(path)?;
            ensure!(all.len() > RESERVED + 16, "the capture is too short");
            let (text, rows) = all.split_at(all.len() - RESERVED);
            let config = TextConfig::load(&args.model)?;
            let passes = args.passes.unwrap_or(config.loop_config.num_passes);
            let vocab = u32::try_from(config.unpadded_vocab_size)?;
            let contexts = args.contexts.clone().unwrap_or_else(|| vec![0, 32768]);
            let steps = if args.steps == 100 {
                DEFAULT_STEPS
            } else {
                args.steps
            };
            let longest = contexts.iter().copied().max().unwrap_or(0).max(text.len());
            let capacity = longest + steps + RESERVED + 64;

            let gpu = Gpu::new(0)?;
            let before = gpu_state()?;
            eprintln!("loading weights");
            let checkpoint = Checkpoint::open(&args.model)?;
            let weights = Weights::load_with_options(
                &checkpoint,
                &config,
                &gpu,
                siphon_cuda::weights::LoadOptions {
                    weights: args.weights,
                    output: args.output,
                    lm_head: args.lm_head,
                    prefill_dense_fp8: args.prefill_dense == siphon_cuda::ops::Products::Fp8,
                    nvfp4_scales: args.nvfp4_scales,
                    mxfp8_experts: args.mxfp8_experts,
                    offload_experts: args.offload_experts,
                },
            )?;
            let mut model = Model::with_formats(
                &gpu,
                config,
                weights,
                passes,
                capacity,
                args.kv,
                args.weights,
            )?;
            args.kv_options.apply(&mut model)?;
            model.set_prefill_dense(args.prefill_dense)?;
            model.set_moe_pruning(args.moe_pruning)?;
            model.set_accept_margin(args.accept_margin)?;
            model.set_spec_beta(args.spec_beta)?;
            super::maybe_calibrate(&mut model, args, Some(text))?;
            println!(
                "{} | {} | driver {} | max clocks SM {} MHz, memory {} MHz | compute processes \
                 before load: {}",
                before.timestamp,
                before.name,
                before.driver,
                before.max_sm_mhz,
                before.max_mem_mhz,
                if before.processes.is_empty() {
                    "none".to_owned()
                } else {
                    before.processes.join(" ")
                },
            );
            let margin_note = if args.accept_margin > 0.0 {
                format!(", accept margin {:.3}", args.accept_margin)
            } else if let Some(b) = args.spec_beta {
                format!(", spec beta {b:.2}")
            } else {
                String::new()
            };
            let lm_head_note = args
                .lm_head
                .map_or_else(String::new, |h| format!(", lm_head {h}"));
            println!(
                "passes {passes}, {} global KV cache, {} weights{lm_head_note} for decode, verify and the \
                 draft's LM head, draft {} {} (weights {}){margin_note}, prompt {} ({} tokens)\n",
                args.kv,
                args.weights,
                args.drafter
                    .as_ref()
                    .map_or_else(|| "bundled".to_owned(), |d| d.display().to_string()),
                args.draft,
                args.draft_weights,
                path.display(),
                text.len()
            );
            if args.verify_widths {
                verify_widths(&mut model, text, rows, &contexts, vocab, args.weights)?;
            }
            if let Some(k) = args.spec {
                let ranking = args.shortlist.as_deref().map(read_ranking).transpose()?;
                let mut options = DraftOptions::parse(&args.draft, ranking.as_deref())?
                    .with_shortlist_budget(args.draft_shortlist, args.draft_context_rows)?;
                options.apply_draft_weights(&args.draft_weights)?;
                let width = if k == 0 {
                    // Priced at each context before its run.
                    Width::Adaptive(WidthPolicy::new(&args.widths, [1.0; VERIFY_ROWS])?)
                } else {
                    Width::Fixed(k)
                };
                let source = args
                    .drafter
                    .as_deref()
                    .map_or(DraftSource::Bundled, DraftSource::Dflash);
                let draft = load_draft(&mut model, &checkpoint, source, capacity, &options)?;
                if args.sampling.is_some() {
                    model.enable_sampling()?;
                }
                let mut speculator = Speculator::with_draft(&model, draft, width)?;
                speculator.set_draft_temp_scale(args.draft_temp_scale)?;
                if args.spec_tree {
                    let branch_strategy = match args.spec_tree_branch {
                        Some(b) => BranchStrategy::Fixed(b),
                        None => BranchStrategy::LowestConfidence { max_depth: 3 },
                    };
                    speculator.set_spec_tree(SpecTreeConfig {
                        enabled: true,
                        secondary_len: args.spec_tree_k2,
                        branch_strategy,
                        min_branch_entropy: args.spec_tree_entropy,
                        ..SpecTreeConfig::two_branch()
                    })?;
                }
                spec(
                    &mut model,
                    &mut speculator,
                    text,
                    rows,
                    &contexts,
                    steps,
                    vocab,
                    args,
                )?;
            }
            Ok(())
        }

        fn verify_widths(
            model: &mut Model,
            text: &[u32],
            rows: &[u32],
            contexts: &[usize],
            vocab: u32,
            weights: WeightFormat,
        ) -> anyhow::Result<()> {
            println!(
                "| context | rows | min ms | median ms | byte model ms | min ms per row | SM MHz \
                 | mem MHz |"
            );
            println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
            for &context in contexts {
                let prompt = prompt(text, context, vocab);
                model.reset()?;
                model.prefill(
                    &prompt,
                    DEFAULT_PREFILL_CHUNK,
                    siphon_cuda::model::PrefillLogits::Last,
                )?;
                let saved = model.save_state()?;
                for m in 1..=8 {
                    let mut times = verify_times(model, &saved, rows, m, VERIFY_REPEATS)?;
                    times.sort_by(f64::total_cmp);
                    let after = gpu_state()?;
                    println!(
                        "| {} | {m} | {:.3} | {:.3} | {:.2} | {:.3} | {} | {} |",
                        prompt.len(),
                        times[0],
                        times[times.len() / 2],
                        modeled_ms(m, weights),
                        times[0] / m as f64,
                        after.sm_mhz,
                        after.mem_mhz
                    );
                }
            }
            println!();
            Ok(())
        }

        /// Prices an adaptive width at the state `saved` (see [`price`]), with the plain
        /// fallback if `fallback`, and returns the label of the speculator's
        /// width.
        fn set_price(
            model: &mut Model,
            speculator: &mut Speculator,
            saved: &SavedState,
            rows: &[u32],
            first: u32,
            context: usize,
            fallback: bool,
        ) -> anyhow::Result<String> {
            Ok(match speculator.width().clone() {
                Width::Adaptive(_) => {
                    let mut policy = price(model, speculator, saved, rows, first)?;
                    let priced = policy
                        .widths()
                        .iter()
                        .map(|&w| format!("{w}: {:.3}", policy.round_ms()[w - 1]))
                        .collect::<Vec<_>>()
                        .join(", ");
                    println!(
                        "round ms by width at context {context}: {priced}; plain step {:.3}, \
                         probe {:.3}",
                        policy.plain().map_or(f64::NAN, |p| p.step_ms),
                        policy.plain().map_or(f64::NAN, |p| p.probe_ms)
                    );
                    if !fallback {
                        policy = policy.with_plain(None)?;
                    }
                    let label = format!(
                        "auto {:?}{}",
                        policy.widths(),
                        if fallback { ", fallback" } else { "" }
                    );
                    speculator.set_width(Width::Adaptive(policy))?;
                    label
                }
                Width::Fixed(k) => format!("k = {k}"),
            })
        }

        /// Appends a sweep to `path` as one JSON line.
        fn write_sweep(
            path: &std::path::Path,
            context: usize,
            first: u32,
            tokens: &[u32],
            rows: &[SweepRow],
        ) -> anyhow::Result<()> {
            let mut line = format!(
                "{{\"context\":{context},\"first\":{first},\"tokens\":{tokens:?},\"drafts\":["
            );
            for (i, row) in rows.iter().enumerate() {
                let sep = if i == 0 { "" } else { "," };
                write!(line, "{sep}{:?}", row.drafts)?;
            }
            line.push_str("],\"confidence\":[");
            for (i, row) in rows.iter().enumerate() {
                let sep = if i == 0 { "" } else { "," };
                write!(line, "{sep}{:?}", row.confidence)?;
            }
            line.push_str("]}\n");
            let mut file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            std::io::Write::write_all(&mut file, line.as_bytes())?;
            println!(
                "  sweep of {} anchors appended to {}",
                rows.len(),
                path.display()
            );
            Ok(())
        }

        #[expect(clippy::too_many_arguments, reason = "the run's inputs")]
        #[expect(
            clippy::too_many_lines,
            reason = "one run per seed, reported as it goes"
        )]
        fn spec(
            model: &mut Model,
            speculator: &mut Speculator,
            text: &[u32],
            rows: &[u32],
            contexts: &[usize],
            steps: usize,
            vocab: u32,
            args: &Args,
        ) -> anyhow::Result<()> {
            let runs: Vec<Sampling> = match args.sampling {
                None => vec![Sampling::GREEDY],
                Some((t, p, m)) => (0..args.seeds)
                    .map(|seed| Sampling::new(t, 0, p, m, seed))
                    .collect::<anyhow::Result<_>>()?,
            };
            for &context in contexts {
                let prompt = prompt(text, context, vocab);
                let mut rates = Vec::with_capacity(runs.len());
                let mut total_tree_rounds = 0usize;
                let mut total_secondary_accepted = 0usize;
                let mut total_rounds = 0usize;
                for &sampling in &runs {
                    model.set_sampling(sampling);
                    model.reset()?;
                    let first = speculator.prefill(model, &prompt, DEFAULT_PREFILL_CHUNK)?;
                    let saved = model.save_state()?;
                    let label = set_price(
                        model,
                        speculator,
                        &saved,
                        rows,
                        first,
                        prompt.len(),
                        args.fallback,
                    )?;

                    // Plain decode from the same state.
                    let mut plain = Vec::with_capacity(steps);
                    let mut token = first;
                    for _ in 0..args.warmup.min(steps) {
                        token = model.step(token, None)?;
                    }
                    model.restore_state(&saved)?;
                    token = first;
                    model.stream().synchronize()?;
                    let started = Instant::now();
                    for _ in 0..steps {
                        token = model.step(token, None)?;
                        plain.push(token);
                    }
                    let plain_seconds = started.elapsed().as_secs_f64();
                    let plain_clocks = gpu_state()?;

                    // Speculation from the same state, after one warmup run that captures the
                    // graphs.
                    model.restore_state(&saved)?;
                    speculator.restart(model, first)?;
                    speculator.generate(model, 16, Drafts::Dspark)?;
                    model.restore_state(&saved)?;
                    speculator.restart(model, first)?;
                    let out = speculator.generate(model, steps, Drafts::Dspark)?;
                    let spec_clocks = gpu_state()?;
                    let stats = speculator.stats();
                    let agree = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
                    let spec_rate = stats.emitted as f64 / stats.wall.as_secs_f64();
                    let plain_rate = steps as f64 / plain_seconds;
                    let per_round =
                        |d: std::time::Duration| d.as_secs_f64() * 1e3 / stats.rounds as f64;
                    let acceptance: Vec<String> = stats
                        .acceptance()
                        .iter()
                        .map(|a| format!("{:.1}%", a * 100.0))
                        .collect();
                    rates.push((spec_rate, plain_rate, stats.tokens_per_round()));
                    total_rounds += stats.rounds;
                    total_tree_rounds += stats.tree_rounds;
                    total_secondary_accepted += stats.secondary_accepted;
                    if args.sampling.is_some() {
                        println!("seed {}:", sampling.seed);
                    }
                    println!("context {} tokens, {steps} generated:", prompt.len());
                    println!(
                        "  plain decode: {plain_rate:.1} tok/s ({:.3} ms per token), SM {} MHz, mem {} MHz",
                        plain_seconds * 1e3 / steps as f64,
                        plain_clocks.sm_mhz,
                        plain_clocks.mem_mhz
                    );
                    println!(
                        "  speculation {label}: {spec_rate:.1} tok/s ({:.2}x), {} rounds, {:.3} tokens \
                     and {:.3} verify rows per round, acceptance by position [{}], SM {} MHz, \
                     mem {} MHz",
                        spec_rate / plain_rate,
                        stats.rounds,
                        stats.tokens_per_round(),
                        stats.rows_per_round(),
                        acceptance.join(", "),
                        spec_clocks.sm_mhz,
                        spec_clocks.mem_mhz
                    );
                    println!("  rounds by width 1 to 8: {:?}", stats.widths);
                    if stats.tree_rounds > 0 {
                        println!(
                            "  spec tree: {} tree rounds, {} secondary branch wins ({:.1}%)",
                            stats.tree_rounds,
                            stats.secondary_accepted,
                            100.0 * stats.secondary_accepted as f64 / stats.tree_rounds as f64
                        );
                    }
                    println!(
                        "  plain steps: {} of {} tokens, {} probes, {:.3} ms per step",
                        stats.stepped.len(),
                        stats.emitted,
                        stats.probes,
                        stats.plain.as_secs_f64() * 1e3 / stats.stepped.len().max(1) as f64
                    );
                    println!(
                        "  per round: {:.3} ms = verify {:.3} + draft {:.3} + host {:.3}",
                        per_round(stats.wall.saturating_sub(stats.plain)),
                        per_round(stats.verify),
                        per_round(stats.draft),
                        per_round(stats.host())
                    );
                    println!(
                        "  agreement with plain decode: first {agree} of {steps} tokens{}",
                        if args.weights == WeightFormat::Fp8 {
                            " (decode reads FP8 weights)"
                        } else {
                            ""
                        }
                    );
                    if let Some(path) = &args.sweep {
                        model.restore_state(&saved)?;
                        speculator.restart(model, first)?;
                        let (tokens, rows) = speculator.sweep(model, steps)?;
                        write_sweep(path, prompt.len(), first, &tokens, &rows)?;
                    }
                }
                if let Some((t, p, m)) = args.sampling {
                    let tree_note = if args.spec_tree {
                        format!(
                            ", tree_rounds {total_tree_rounds}/{total_rounds}, secondary_accepted {total_secondary_accepted}"
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "context {} tokens, temperature {t}, top-p {p}, min-p {m}, median of {} seeds: \
                         speculation {:.1} tok/s, plain decode {:.1} tok/s, {:.3} tokens per \
                         round{tree_note}\n",
                        prompt.len(),
                        rates.len(),
                        median(rates.iter().map(|r| r.0)),
                        median(rates.iter().map(|r| r.1)),
                        median(rates.iter().map(|r| r.2))
                    );
                }
            }
            Ok(())
        }

        /// The median of `values`, the mean of the middle two for an even count.
        fn median(values: impl Iterator<Item = f64>) -> f64 {
            let mut v: Vec<f64> = values.collect();
            v.sort_by(f64::total_cmp);
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                f64::midpoint(v[n / 2 - 1], v[n / 2])
            }
        }
    }
}
