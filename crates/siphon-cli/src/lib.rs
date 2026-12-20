//! Siphon Rust library API and CLI entry point.
//!
//! Exposes Siphon's chat framing & tokenizer ([`chat`]), streaming reasoning/tool-call
//! parser ([`parse`]), stop-string filter ([`stop`]), engine scheduler ([`engine`]), and
//! ergonomic high-level [`Siphon`] SDK alongside the `siphon` CLI binary.

#[cfg(feature = "archive")]
mod archive;
mod bench;
mod kernels;
mod plan;
pub mod sdk;
mod serve;
mod worker;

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

fn pack_command() -> Command {
    Command::new("pack")
        .about("Pack a DeepSeek-V4.1 or Mistral 5 checkpoint into a ready-to-serve quantized Hugging Face directory")
        .arg(
            Arg::new("src_dir")
                .value_name("SRC_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Source checkpoint directory")
                .required(true),
        )
        .arg(
            Arg::new("dst_dir")
                .value_name("DST_DIR")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Destination directory for sharded safetensors + quantization manifest")
                .required(true),
        )
        .arg(
            Arg::new("recipe")
                .long("recipe")
                .value_name("RECIPE")
                .value_parser([
                    "5090-maxq",
                    "5090-1m",
                    "24g",
                    "nvfp4",
                    "spark-2x-3bpw",
                    "spark-2x-2.9bpw",
                    "spark-2x-2.7bpw",
                    "spark-2x-w2-nvfp4",
                    "spark-2x-backheavy",
                ])
                .help("Quantization recipe (DeepSeek-V4.1: spark-2x-3bpw, spark-2x-2.9bpw, spark-2x-2.7bpw, spark-2x-w2-nvfp4, spark-2x-backheavy, nvfp4; Mistral 5: 5090-maxq, 5090-1m, 24g, nvfp4)"),
        )
        .arg(
            Arg::new("stage")
                .long("stage")
                .value_name("START..END")
                .help("Optional pipeline-parallel stage half-open layer range for DeepSeek-V4.1 (e.g. 0..20 or 20..40)"),
        )
        .arg(
            Arg::new("calib_lat")
                .long("calib-lat")
                .value_name("PATH")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .help("Optional shared Sigma_lat calibration file (lat_cov.bin) enabling Mistral 5 V3 Full-768 W1 + GH^0.5 W2 LDLQ"),
        )
}

fn is_dsv41_checkpoint_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(text) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let top = root.get("model_type").and_then(serde_json::Value::as_str);
    let inner = root
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str);
    matches!(top, Some("deepseek_v41" | "deepseek_v41_text"))
        || matches!(inner, Some("deepseek_v41" | "deepseek_v41_text"))
}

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
            serve::command(),
            bench::command(),
            worker::command(),
            kernels::command(),
            pack_command(),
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
        "bench" => bench::run(matches),
        "worker" => worker::run(matches),
        "kernels" => kernels::run(matches),
        "pack" => run_pack(matches),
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

fn run_pack(mut matches: clap::ArgMatches) -> anyhow::Result<()> {
    let src = matches
        .remove_one::<PathBuf>("src_dir")
        .expect("src_dir is required");
    let dst = matches
        .remove_one::<PathBuf>("dst_dir")
        .expect("dst_dir is required");
    let recipe_opt = matches.remove_one::<String>("recipe");
    let stage_opt = matches.remove_one::<String>("stage");
    let is_dsv41 = is_dsv41_checkpoint_dir(&src)
        || matches!(
            recipe_opt.as_deref(),
            Some(
                "spark-2x-3bpw"
                    | "spark-2x-2.9bpw"
                    | "spark-2x-2.7bpw"
                    | "spark-2x-w2-nvfp4"
                    | "spark-2x-backheavy"
            )
        );
    if is_dsv41 {
        let recipe_str = recipe_opt.as_deref().unwrap_or("spark-2x-3bpw");
        let recipe = siphon_runtime::dsv41_pack::Dsv41PackRecipe::parse(recipe_str)?;
        let stage = stage_opt
            .as_deref()
            .map(worker::parse_layer_range)
            .transpose()?;
        let opts = match stage {
            Some((s, e)) => siphon_runtime::dsv41_pack::Dsv41PackOptions::for_stage(recipe, s, e),
            None => siphon_runtime::dsv41_pack::Dsv41PackOptions::full(recipe),
        };
        let summary = siphon_runtime::dsv41_pack::pack_dsv41_checkpoint(&src, &dst, &opts)?;
        eprintln!(
            "packed DeepSeek-V4.1 ({}) -> {} ({} shards, {} engram shards, {} tensors, {:.2} GiB in {:.1}s)",
            summary.recipe.as_str(),
            dst.display(),
            summary.num_shards,
            summary.num_engram_shards,
            summary.num_tensors,
            summary.total_written_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            summary.elapsed_secs
        );
        return Ok(());
    }
    if let Some(st) = stage_opt {
        anyhow::bail!("--stage {st} is currently supported only for DeepSeek-V4.1 checkpoints");
    }
    let recipe_str = recipe_opt.as_deref().unwrap_or("5090-maxq");
    let calib_lat = matches.remove_one::<PathBuf>("calib_lat").or_else(|| {
        std::env::var_os("SIPHON_CALIB_LAT")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    let recipe = siphon_runtime::mistral5_pack::PackRecipe::parse(recipe_str)?;
    siphon_runtime::mistral5_pack::pack_mistral5_checkpoint_with_calib(
        &src,
        &dst,
        recipe,
        calib_lat.as_deref(),
    )?;
    Ok(())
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
}
