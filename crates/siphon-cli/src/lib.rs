//! Siphon Rust library API and CLI entry point.
//!
//! Exposes Siphon's chat framing & tokenizer ([`chat`]), streaming reasoning/tool-call
//! parser ([`parse`]), stop-string filter ([`stop`]), engine scheduler ([`engine`]), and
//! ergonomic high-level [`Siphon`] SDK alongside the `siphon` CLI binary.

#[cfg(feature = "archive")]
mod archive;
mod bench;
mod plan;
pub mod sdk;
mod serve;

use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Arg, ArgAction, Command, ValueHint, value_parser};
use clap_complete::{Generator as _, Shell};

pub use sdk::{ChatMessage, ChatRequest, ChatResponse, Siphon, load_vocab_and_config};
pub use serve::{
    chat,
    engine::{
        self, Engine, Event, Finish, Job, Options as EngineOptions, Refused, start_batch_model,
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
                .about("Show the model configuration and list checkpoint tensors")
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
                ),
            plan::command(),
            serve::command(),
            bench::command(),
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
            let listing = if matches.get_flag("all") {
                Listing::All
            } else {
                Listing::Grouped
            };
            inspect(&dir, listing)
        }
        "plan" => plan::run(matches),
        "bench" => bench::run(matches),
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
