//! Siphon Rust library API and CLI entry point.
//!
//! Exposes Siphon's chat framing & tokenizer ([`chat`]), streaming reasoning/tool-call
//! parser ([`parse`]), stop-string filter ([`stop`]), engine scheduler ([`engine`]), and
//! ergonomic high-level [`Siphon`] SDK alongside the `siphon` CLI binary.

#[cfg(feature = "archive")]
mod archive;
mod bench;
mod kernels;
mod pack;
pub(crate) use pack::is_dsv41_checkpoint_dir;
mod plan;
mod run;
pub mod sdk;
mod serve;
mod worker;

/// Auto-discovers a sibling or bundled `DFlash-2` speculative drafter directory for `model_dir`
/// (checks `<name>-assistant`, `<name>-dflash`, `<name>-dflash2`, and `<model_dir>/drafter`).
///
/// Only returns a candidate whose `config.json` explicitly declares DFlash-2 metadata
/// (`"dflash"`, `"candidate_selector"`, or `"block_size"`), preventing false positives.
#[must_use]
pub(crate) fn discover_sibling_dflash_dir(model_dir: &Path) -> Option<PathBuf> {
    let trimmed = model_dir.components().as_path();
    let mut candidates = Vec::with_capacity(4);
    if let (Some(parent), Some(stem)) = (trimmed.parent(), trimmed.file_name()) {
        let stem = stem.to_string_lossy();
        for suffix in ["-assistant", "-dflash", "-dflash2"] {
            candidates.push(parent.join(format!("{stem}{suffix}")));
        }
    }
    candidates.push(trimmed.join("drafter"));
    for dir in candidates {
        let cfg_path = dir.join("config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path)
            && (raw.contains("\"dflash")
                || raw.contains("\"candidate_selector\"")
                || raw.contains("\"block_size\""))
        {
            return Some(dir);
        }
    }
    None
}

use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use clap_complete::{Generator as _, Shell};

pub use laminar_core::graph;
pub use sdk::{ChatMessage, ChatRequest, ChatResponse, Siphon, load_vocab_and_config};
pub use serve::{
    chat,
    engine::{
        self, Engine, Event, Finish, Job, Options as EngineOptions, ParallelMode, Refused,
        start_batch_model,
    },
    invalid, parse,
    request::SamplingDefaults,
    stop,
};
pub use siphon::{
    BackendKind, BatchModel, Checkpoint, GenericConfig, ModelArch, ModelCapabilities, ModelConfig,
    Qwen4Config, SamplingParams, SpecStepOutput, TextConfig, TransformerConfig, detect_model_arch,
};

fn command() -> Command {
    Command::new("siphon")
        .bin_name("siphon")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Serve, plan, and inspect LLM checkpoints")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommands([
            Command::new("inspect")
                .about("Show the model configuration, checkpoint tensors, or lowered siphon-graph IR")
                .args_override_self(true)
                .arg(
                    Arg::new("model_dir")
                        .value_name("MODEL_DIR")
                        .value_hint(ValueHint::DirPath)
                        .value_parser(value_parser!(PathBuf))
                        .help("Directory containing the model configuration and weights")
                        .required(true),
                )
                .arg(
                    Arg::new("all")
                        .long("all")
                        .action(ArgAction::SetTrue)
                        .help("List each tensor individually"),
                )
                .arg(
                    Arg::new("graph")
                        .long("graph")
                        .action(ArgAction::SetTrue)
                        .help("Lower config.json into siphon-graph IR, run fusion passes, and plan the activation arena"),
                )
                .arg(
                    Arg::new("backend")
                        .long("backend")
                        .value_name("PROFILE")
                        .default_value("cuda-sm120")
                        .value_parser(value_parser!(graph::BackendProfile))
                        .help("Target backend profile for --graph (cuda-sm120, cuda-sm89, metal, cpu, vulkan)"),
                )
                .arg(
                    Arg::new("batch")
                        .long("batch")
                        .value_name("N")
                        .default_value("1")
                        .value_parser(value_parser!(usize))
                        .help("Batch size for --graph activation arena planning"),
                )
                .arg(
                    Arg::new("seq_len")
                        .long("seq-len")
                        .value_name("N")
                        .default_value("1")
                        .value_parser(value_parser!(usize))
                        .help("Sequence length per stream for --graph planning (1 for decode)"),
                )
                .arg(
                    Arg::new("kv_len")
                        .long("kv-len")
                        .value_name("N")
                        .default_value("4096")
                        .value_parser(value_parser!(usize))
                        .help("Per-stream KV cache length in tokens for --graph sizing"),
                )
                .arg(
                    Arg::new("offload_experts")
                        .long("offload-experts")
                        .value_name("N")
                        .default_value("0")
                        .value_parser(value_parser!(usize))
                        .help("Number of MoE layers to offload to CPU SIMD for --graph"),
                )
                .arg(
                    Arg::new("json")
                        .long("json")
                        .action(ArgAction::SetTrue)
                        .help("Emit the optimized siphon-graph IR as JSON (with --graph)"),
                ),
            plan::command(),
            run::command(),
            serve::command(),
            bench::command(),
            worker::command(),
            kernels::command(),
            pack::pack_command(),
            pack::eval_dsv41_command(),
            #[cfg(feature = "archive")]
            archive::command(),
            Command::new("completions")
                .about("Print a shell completion script")
                .arg(
                    Arg::new("shell")
                        .value_name("SHELL")
                        .value_parser(clap::builder::EnumValueParser::<Shell>::new())
                        .required(true),
                ),
        ])
}

/// Runs the `siphon` CLI with the current process arguments.
pub fn run_cli() -> ExitCode {
    let process_started = std::time::SystemTime::now();
    let mut command = command();
    let (name, mut matches) = command
        .get_matches_mut()
        .remove_subcommand()
        .expect("a subcommand is required");

    let result = match name.as_str() {
        "inspect" => {
            let dir = matches
                .remove_one::<PathBuf>("model_dir")
                .expect("a model directory is required");
            if matches.get_flag("graph") {
                let opts = GraphInspectOptions {
                    backend: matches
                        .remove_one::<graph::BackendProfile>("backend")
                        .unwrap_or(graph::BackendProfile::CudaSm120),
                    batch: matches.remove_one::<usize>("batch").unwrap_or(1),
                    seq_len: matches.remove_one::<usize>("seq_len").unwrap_or(1),
                    kv_len: matches.remove_one::<usize>("kv_len").unwrap_or(4096),
                    offload_experts: matches.remove_one::<usize>("offload_experts").unwrap_or(0),
                    json: matches.get_flag("json"),
                };
                inspect_graph(&dir, opts)
            } else {
                let listing = if matches.get_flag("all") {
                    Listing::All
                } else {
                    Listing::Grouped
                };
                inspect(&dir, listing)
            }
        }
        "plan" => plan::run(matches),
        "run" => run::run(matches),
        "bench" => bench::run(matches),
        "worker" => worker::run(matches),
        "kernels" => kernels::run(matches),
        "pack" => pack::run_pack(matches),
        "eval-dsv41" => pack::run_eval_dsv41(matches),
        "serve" => {
            let subcommand = command
                .find_subcommand_mut("serve")
                .expect("serve is defined");
            return serve::run(subcommand, &matches, process_started)
                .unwrap_or_else(|error| error.exit());
        }
        #[cfg(feature = "archive")]
        "archive" => archive::run(&matches),
        "completions" => {
            let shell = matches
                .remove_one::<Shell>("shell")
                .expect("a shell is required");
            command.build();
            shell
                .try_generate(&command, &mut io::stdout().lock())
                .map_err(Into::into)
        }
        _ => unreachable!("clap accepted unknown subcommand {name}"),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Clone, Copy)]
enum Listing {
    /// One row per name pattern, with layer and expert indices replaced by `*`.
    Grouped,
    All,
}

#[derive(Clone, Copy)]
struct GraphInspectOptions {
    backend: graph::BackendProfile,
    batch: usize,
    seq_len: usize,
    kv_len: usize,
    offload_experts: usize,
    json: bool,
}

fn inspect_graph(dir: &Path, opts: GraphInspectOptions) -> anyhow::Result<()> {
    let config = laminar_core::ModelConfig::load(dir)?;
    let mut build_opts = graph::GraphBuildOptions::for_model(&config);
    build_opts.kv_cache_len = opts.kv_len;

    let raw_graph = graph::build_model_graph(&config, &build_opts)?;
    let mut caps = opts.backend.caps();
    if opts.offload_experts > 0 {
        caps = caps.with_offload_experts(opts.offload_experts);
    }
    let report = graph::optimize_graph(&raw_graph, &caps);
    let plan = graph::plan_memory(
        &report.graph,
        opts.batch,
        opts.seq_len,
        graph::DEFAULT_BUFFER_ALIGN,
    )?;

    if opts.json {
        println!("{}", report.graph.to_json_pretty()?);
        return Ok(());
    }

    println!("{}", config.summary_line());
    println!(
        "backend {} | nodes {} -> {} (-{} fused rewrites, {} offloaded MoE layers, pdl={})",
        caps.profile,
        report.original_nodes,
        report.optimized_nodes,
        report.fused_count,
        report.offloaded_moe_layers,
        caps.pdl_overlap
    );
    print!("{}", report.graph.format_summary());
    print!("{}", plan.format_summary());
    Ok(())
}

fn inspect(dir: &Path, listing: Listing) -> anyhow::Result<()> {
    let config = ModelConfig::load(dir)?;
    println!("{}", config.summary_line());

    let checkpoint = Checkpoint::open(dir)?;
    let mut total = 0;
    let mut groups: BTreeMap<(String, String), (usize, usize, Vec<usize>)> = BTreeMap::new();
    for (name, entry) in checkpoint.tensors() {
        total += entry.byte_len();
        match listing {
            Listing::All => println!(
                "{name:<72} {:<9} {:?}",
                format!("{:?}", entry.dtype),
                entry.shape
            ),
            Listing::Grouped => {
                let key = (pattern(name), format!("{:?}", entry.dtype));
                let group = groups.entry(key).or_insert((0, 0, entry.shape.clone()));
                group.0 += 1;
                group.1 += entry.byte_len();
            }
        }
    }
    if let Listing::Grouped = listing {
        println!(
            "{:<72} {:<9} {:>6} {:>10}  shape",
            "pattern", "dtype", "count", "MiB"
        );
        for ((pat, dtype), (count, bytes, shape)) in groups {
            let mib = bytes as f64 / (1024.0 * 1024.0);
            println!("{pat:<72} {dtype:<9} {count:>6} {mib:>10.1}  {shape:?}");
        }
    }
    let gib = total as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "total: {} tensors, {gib:.2} GiB",
        checkpoint.tensors().count()
    );
    Ok(())
}

/// Replaces decimal path components like `.12.` with `.*.` so repeated layers group together.
fn pattern(name: &str) -> String {
    name.split('.')
        .map(|part| {
            if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                "*"
            } else {
                part
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inspect_graph_flags() {
        let matches = command()
            .try_get_matches_from([
                "siphon",
                "inspect",
                "/tmp/model",
                "--graph",
                "--backend",
                "metal",
                "--batch",
                "4",
                "--seq-len",
                "2",
                "--kv-len",
                "8192",
                "--offload-experts",
                "8",
            ])
            .expect("inspect --graph flags should parse");
        let (sub, sub_m) = matches.subcommand().expect("inspect subcommand");
        assert_eq!(sub, "inspect");
        assert!(sub_m.get_flag("graph"));
        assert_eq!(
            sub_m.get_one::<graph::BackendProfile>("backend"),
            Some(&graph::BackendProfile::Metal)
        );
        assert_eq!(sub_m.get_one::<usize>("batch"), Some(&4));
        assert_eq!(sub_m.get_one::<usize>("seq_len"), Some(&2));
        assert_eq!(sub_m.get_one::<usize>("kv_len"), Some(&8192));
        assert_eq!(sub_m.get_one::<usize>("offload_experts"), Some(&8));
    }

    #[test]
    fn parses_pack_dsv41_recipes_and_stage_flag() {
        for (recipe, stage) in [
            ("spark-2x-3bpw", Some("0..20")),
            ("spark-2x-2.9bpw", Some("20..40")),
            ("spark-2x-2.7bpw", Some("0..20")),
            ("spark-2x-w2-nvfp4", Some("20..40")),
            ("spark-2x-backheavy", None),
            ("spark-2x-heavy-2.6bpw", Some("20..40")),
            ("spark-2x-dense-nvfp4", None),
            ("spark-2x-2.4bpw-asym", Some("0..20")),
            ("spark-1x-2bpw", None),
            ("spark-1x-extreme", None),
            ("nvfp4", None),
        ] {
            let mut argv = vec![
                "siphon",
                "pack",
                "/tmp/src_ds41",
                "/tmp/dst_ds41",
                "--recipe",
                recipe,
            ];
            if let Some(st) = stage {
                argv.push("--stage");
                argv.push(st);
            }
            let m = command()
                .try_get_matches_from(argv)
                .unwrap_or_else(|e| panic!("pack --recipe {recipe} should parse: {e}"));
            let (sub, sub_m) = m.subcommand().expect("pack subcommand");
            assert_eq!(sub, "pack");
            assert_eq!(
                sub_m.get_one::<String>("recipe").map(String::as_str),
                Some(recipe)
            );
            assert_eq!(sub_m.get_one::<String>("stage").map(String::as_str), stage);
            if let Some(st) = stage {
                let (s, e) = worker::parse_layer_range(st).expect("parse stage range");
                assert!(s < e);
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies DFly-2, delta, eval-dsv41-ppl multi-recipe, and Hybrid LDLQ CLI flags"
    )]
    fn parses_pack_dfly2_delta_and_eval_dsv41_flags() {
        let m_dfly = command()
            .try_get_matches_from([
                "siphon",
                "pack",
                "/tmp/dfly2_src",
                "/tmp/dfly2_dst",
                "--dfly2",
                "--absvq-experts",
            ])
            .expect("pack --dfly2 should parse");
        let (sub, sub_m) = m_dfly.subcommand().expect("pack");
        assert_eq!(sub, "pack");
        assert!(sub_m.get_flag("dfly2"));
        assert!(sub_m.get_flag("absvq_experts"));

        let m_delta = command()
            .try_get_matches_from([
                "siphon",
                "pack",
                "/tmp/raw_ds41",
                "/tmp/stage1_backheavy",
                "--recipe",
                "spark-2x-backheavy",
                "--stage",
                "20..40",
                "--delta-from",
                "/tmp/stage1_3bpw",
                "--only-matrix",
                "w2",
            ])
            .expect("pack --delta-from should parse");
        let (_, dm) = m_delta.subcommand().expect("pack");
        assert_eq!(
            dm.get_one::<PathBuf>("delta_from"),
            Some(&PathBuf::from("/tmp/stage1_3bpw"))
        );
        assert_eq!(
            dm.get_one::<String>("only_matrix").map(String::as_str),
            Some("w2")
        );

        let m_eval = command()
            .try_get_matches_from([
                "siphon",
                "eval-dsv41-ppl",
                "/tmp/raw_ds41",
                "--recipe",
                "spark-2x-heavy-2.6bpw",
                "--dense-nvfp4",
                "--ref-logits",
                "/tmp/ref.bin",
                "--max-tokens",
                "512",
            ])
            .expect("eval-dsv41-ppl alias should parse");
        let (sub_e, em) = m_eval.subcommand().expect("eval-dsv41");
        assert_eq!(sub_e, "eval-dsv41");
        assert!(em.get_flag("dense_nvfp4"));
        assert!(!em.get_flag("dense_t16k8"));
        assert_eq!(em.get_one::<usize>("max_tokens"), Some(&512));

        let m_t16k8 = command()
            .try_get_matches_from([
                "siphon",
                "eval-dsv41",
                "/tmp/raw_ds41",
                "--recipe",
                "dense-t16k8-only",
                "--dense-t16k8",
            ])
            .expect("eval-dsv41 --dense-t16k8 should parse");
        let (_, tm) = m_t16k8.subcommand().expect("eval-dsv41");
        assert!(tm.get_flag("dense_t16k8"));
        assert_eq!(
            tm.get_one::<String>("recipe").map(String::as_str),
            Some("dense-t16k8-only")
        );

        let m_multi = command()
            .try_get_matches_from([
                "siphon",
                "eval-dsv41-ppl",
                "/tmp/raw_ds41",
                "--recipes",
                "raw,spark-2x-3bpw,spark-2x-backheavy,spark-2x-heavy-2.6bpw,dense-nvfp4-only,spark-2x-dense-nvfp4,spark-2x-2.4bpw-asym,spark-2x-2.4bpw-asym+ldlq,spark-1x-2bpw,spark-1x-extreme",
                "--max-tokens",
                "128",
                "--cpu",
                "--ldlq",
                "--ldlq-damp",
                "0.20",
                "--ldlq-cal-tokens",
                "512",
            ])
            .expect("eval-dsv41-ppl --recipes --ldlq should parse");
        let (sub_m2, mm) = m_multi.subcommand().expect("eval-dsv41");
        assert_eq!(sub_m2, "eval-dsv41");
        let list: Vec<&str> = mm
            .get_many::<String>("recipes")
            .expect("recipes")
            .map(String::as_str)
            .collect();
        assert_eq!(list.len(), 10);
        assert_eq!(list[0], "raw");
        assert_eq!(list[6], "spark-2x-2.4bpw-asym");
        assert_eq!(list[7], "spark-2x-2.4bpw-asym+ldlq");
        assert_eq!(list[8], "spark-1x-2bpw");
        assert_eq!(list[9], "spark-1x-extreme");
        assert!(mm.get_flag("cpu"));
        assert!(mm.get_flag("ldlq"));
        assert_eq!(mm.get_one::<f64>("ldlq_damp"), Some(&0.20));
        assert_eq!(mm.get_one::<f64>("ldlq_hw2_shrinkage"), Some(&16.0));
        assert_eq!(
            mm.get_one::<String>("output_gain_correction")
                .map(String::as_str),
            Some("off")
        );
        assert!(!mm.get_flag("ldlq_joint_scale_refit"));
        assert_eq!(
            mm.get_one::<String>("ldlq_scale_distill")
                .map(String::as_str),
            Some("off")
        );
        assert_eq!(mm.get_one::<usize>("ldlq_cal_tokens"), Some(&512));
        assert_eq!(mm.get_one::<usize>("max_tokens"), Some(&128));

        let m_pack_ldlq = command()
            .try_get_matches_from([
                "siphon",
                "pack-dsv41",
                "/tmp/src_ds41",
                "/tmp/dst_ds41",
                "--recipe",
                "spark-2x-2.4bpw-asym",
                "--ldlq",
                "--ldlq-damp",
                "0.50",
                "--ldlq-w2-damp",
                "0.10",
                "--ldlq-hw2-shrinkage",
                "24.0",
                "--output-gain-correction",
                "hessian",
                "--ldlq-joint-scale-refit",
                "--ldlq-scale-distill",
                "block-adam",
                "--ldlq-cal-tokens",
                "2048",
            ])
            .expect("pack-dsv41 --recipe spark-2x-2.4bpw-asym --ldlq should parse");
        let (sub_pl, plm) = m_pack_ldlq.subcommand().expect("pack");
        assert_eq!(sub_pl, "pack");
        assert!(plm.get_flag("ldlq"));
        assert_eq!(plm.get_one::<f64>("ldlq_damp"), Some(&0.50));
        assert_eq!(plm.get_one::<f64>("ldlq_w2_damp"), Some(&0.10));
        assert_eq!(plm.get_one::<f64>("ldlq_hw2_shrinkage"), Some(&24.0));
        assert_eq!(
            plm.get_one::<String>("output_gain_correction")
                .map(String::as_str),
            Some("hessian")
        );
        assert!(plm.get_flag("ldlq_joint_scale_refit"));
        assert_eq!(
            plm.get_one::<String>("ldlq_scale_distill")
                .map(String::as_str),
            Some("block-adam")
        );
        assert_eq!(plm.get_one::<usize>("ldlq_cal_tokens"), Some(&2048));
    }

    #[test]
    fn sibling_dflash_drafter_auto_discovery_validates_config() {
        let tmp =
            std::env::temp_dir().join(format!("siphon_dflash_discover_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let model = tmp.join("Muse-Test-30B");
        let assistant = tmp.join("Muse-Test-30B-assistant");
        std::fs::create_dir_all(&model).expect("mkdir model");
        std::fs::create_dir_all(&assistant).expect("mkdir assistant");

        // Unrelated sibling without DFlash config must not match.
        std::fs::write(assistant.join("config.json"), r#"{"model_type":"llama"}"#).expect("write");
        assert!(discover_sibling_dflash_dir(&model).is_none());

        // Valid DFlash-2 sibling config matches.
        std::fs::write(
            assistant.join("config.json"),
            r#"{"model_type":"dflash","block_size":16}"#,
        )
        .expect("write");
        assert_eq!(discover_sibling_dflash_dir(&model), Some(assistant));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
