//! `siphon run` (alias `siphon chat`): interactive local terminal chat REPL and one-shot
//! streaming prompt runner built on [`crate::Siphon`].

use std::{
    io::{self, BufRead as _, IsTerminal as _, Write as _},
    ops::ControlFlow,
    path::PathBuf,
    time::Instant,
};

use anyhow::Result;
use clap::{ArgMatches, Command, CommandFactory as _, FromArgMatches as _, Parser, ValueHint};
use siphon::{BackendKind, SamplingParams};

use crate::{
    ChatMessage, ChatRequest, EngineOptions, Siphon,
    serve::{
        chat::{DEFAULT_EFFORT, Thinking, effort},
        parse::Delta,
    },
};

/// Run an interactive terminal chat session or a one-shot streaming prompt against a local model.
#[derive(Parser)]
#[command(name = "run", visible_alias = "chat", args_override_self = true)]
struct Args {
    /// Directory containing the model configuration and weights.
    #[arg(value_name = "MODEL_DIR", value_hint = ValueHint::DirPath)]
    model_dir: PathBuf,
    /// Optional single-turn prompt (omit for an interactive multi-turn chat REPL).
    #[arg(value_name = "PROMPT")]
    prompt: Option<String>,
    /// Optional system prompt prepended to the conversation.
    #[arg(long, short = 's', value_name = "TEXT")]
    system: Option<String>,
    /// Execution backend (`auto`, `cuda`, `metal`, `vulkan`, or `cpu`).
    #[arg(
        long,
        visible_alias = "device",
        value_name = "BACKEND",
        default_value = "auto",
        value_parser = ["auto", "cuda", "rocm", "hip", "metal", "vulkan", "cpu"]
    )]
    backend: String,
    /// Speculative decoding mode (`auto`, `none`, `dflash2`, `dspark`, `dfly2`, `lookup`).
    #[arg(
        long,
        value_name = "MODE",
        default_value = "auto",
        value_parser = ["auto", "none", "dflash2", "dspark", "dfly2", "lookup"]
    )]
    spec: String,
    /// External DFlash-2 drafter directory (auto-discovered from sibling `*-assistant` when `--spec auto`).
    #[arg(
        long,
        visible_alias = "drafter",
        value_name = "DIR",
        value_hint = ValueHint::DirPath
    )]
    dflash: Option<PathBuf>,
    /// Maximum tokens generated per assistant turn.
    #[arg(long, short = 'n', value_name = "COUNT", default_value_t = 1024)]
    max_tokens: usize,
    /// KV cache context limit in tokens.
    #[arg(long, value_name = "POSITIONS")]
    context: Option<usize>,
    /// Sampling temperature (0.0 = greedy; omit to use checkpoint `generation_config.json`).
    #[arg(long, visible_alias = "temperature", value_name = "FLOAT")]
    temp: Option<f32>,
    /// Nucleus sampling top-p.
    #[arg(long, value_name = "FLOAT", default_value_t = 0.95)]
    top_p: f32,
    /// Top-k sampling cutoff.
    #[arg(long, value_name = "COUNT", default_value_t = 20)]
    top_k: u32,
    /// Reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`, or `off`).
    #[arg(
        long,
        value_name = "LEVEL",
        default_value = "high",
        value_parser = ["low", "medium", "high", "xhigh", "max", "off", "none"]
    )]
    effort: String,
    /// Disable reasoning / thinking output.
    #[arg(long)]
    no_thinking: bool,
    /// Optional prebuilt Laminar kernel bundle directory.
    #[arg(long, value_name = "DIR", value_hint = ValueHint::DirPath)]
    kernels: Option<PathBuf>,
}

/// Defines the `siphon run` / `siphon chat` subcommand.
#[must_use]
pub fn command() -> Command {
    Args::command()
}

fn resolve_backend(raw: &str) -> Result<BackendKind> {
    match raw {
        "auto" => {
            if cfg!(any(target_os = "linux", target_os = "windows")) {
                Ok(BackendKind::Cuda)
            } else if cfg!(target_os = "macos") {
                Ok(BackendKind::Metal)
            } else {
                Ok(BackendKind::Cpu)
            }
        }
        "cuda" => Ok(BackendKind::Cuda),
        "rocm" | "hip" => Ok(BackendKind::Rocm),
        "metal" => Ok(BackendKind::Metal),
        "vulkan" => Ok(BackendKind::Vulkan),
        "cpu" => Ok(BackendKind::Cpu),
        other => anyhow::bail!("unsupported backend {other:?}"),
    }
}

fn resolve_thinking(args: &Args) -> Result<Thinking> {
    if args.no_thinking || matches!(args.effort.as_str(), "off" | "none") {
        return Ok(Thinking::Off);
    }
    let val = serde_json::Value::String(args.effort.clone());
    let eff = effort("effort", Some(&val)).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(Thinking::Effort(eff))
}

fn run_turn(
    rt: &Siphon,
    messages: &[ChatMessage],
    args: &Args,
    thinking: Thinking,
    color: bool,
) -> Result<(String, usize, f64, f64)> {
    let mut req = ChatRequest::from_messages(messages.to_vec())
        .with_max_tokens(args.max_tokens)
        .with_thinking(thinking);
    if let Some(temp) = args.temp {
        req = req.with_sampling(SamplingParams {
            temperature: temp,
            top_p: args.top_p,
            top_k: args.top_k,
            ..SamplingParams::default()
        });
    }

    let t0 = Instant::now();
    let mut first_tok_s: Option<f64> = None;
    let mut in_reasoning = false;
    let mut stdout = io::stdout().lock();

    let resp = rt.chat_stream(&req, |delta: &Delta| {
        if !delta.reasoning.is_empty() {
            if first_tok_s.is_none() {
                first_tok_s = Some(t0.elapsed().as_secs_f64());
            }
            if !in_reasoning {
                in_reasoning = true;
                if color {
                    let _ = writeln!(stdout, "\x1b[2m<think>");
                } else {
                    let _ = writeln!(stdout, "<think>");
                }
            }
            let _ = write!(stdout, "{}", delta.reasoning);
            let _ = stdout.flush();
        }
        if !delta.content.is_empty() {
            if first_tok_s.is_none() {
                first_tok_s = Some(t0.elapsed().as_secs_f64());
            }
            if in_reasoning {
                in_reasoning = false;
                if color {
                    let _ = write!(stdout, "\n</think>\x1b[0m\n\n");
                } else {
                    let _ = write!(stdout, "\n</think>\n\n");
                }
            }
            let _ = write!(stdout, "{}", delta.content);
            let _ = stdout.flush();
        }
        ControlFlow::Continue(())
    })?;

    if in_reasoning {
        if color {
            let _ = write!(stdout, "\n</think>\x1b[0m");
        } else {
            let _ = write!(stdout, "\n</think>");
        }
    }
    let _ = writeln!(stdout);
    let _ = stdout.flush();

    let total_s = t0.elapsed().as_secs_f64();
    let ttft_s = first_tok_s.unwrap_or(total_s);
    let gen_s = (total_s - ttft_s).max(1e-6);
    let tok_s = if resp.completion_tokens > 1 {
        (resp.completion_tokens - 1) as f64 / gen_s
    } else {
        resp.completion_tokens as f64 / total_s.max(1e-6)
    };
    Ok((resp.content, resp.completion_tokens, ttft_s, tok_s))
}

/// Executes `siphon run` / `siphon chat` for parsed CLI arguments.
pub fn run(mut matches: ArgMatches) -> Result<()> {
    let args = Args::from_arg_matches_mut(&mut matches)?;
    siphon_runtime::jit::set_kernel_bundle_dir(args.kernels.clone());

    let mut opts = EngineOptions::for_model_dir(&args.model_dir);
    opts.backend = resolve_backend(&args.backend)?;
    opts.streams = 1;
    opts.capacity = args.context;
    opts.spec_mode.clone_from(&args.spec);
    opts.drafter = args.dflash.clone().or_else(|| {
        if matches!(args.spec.as_str(), "auto" | "dfly2")
            && siphon::Dfly2Spec::is_dfly2_dir(&args.model_dir)
        {
            eprintln!(
                "[siphon] auto-detected bundled DFly2.1 drafter in {} (pass --spec none to disable)",
                args.model_dir.display()
            );
            Some(args.model_dir.clone())
        } else if matches!(args.spec.as_str(), "auto" | "dflash2") {
            let found = crate::discover_sibling_dflash_dir(&args.model_dir);
            if let Some(ref dir) = found {
                eprintln!(
                    "[siphon] auto-detected sibling DFlash-2 drafter: {} (pass --spec none to disable)",
                    dir.display()
                );
            }
            found
        } else {
            None
        }
    });
    if args.temp == Some(0.0) {
        opts.greedy = true;
    }

    let thinking = resolve_thinking(&args)?;
    let color = io::stdout().is_terminal();

    let t_load = Instant::now();
    let rt = Siphon::load(&args.model_dir, &opts)?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = &args.system {
        messages.push(ChatMessage::system(sys));
    }

    if let Some(prompt) = &args.prompt {
        messages.push(ChatMessage::user(prompt));
        let (_, n_gen, ttft_s, speed) = run_turn(&rt, &messages, &args, thinking, color)?;
        eprintln!("[{n_gen} tok | TTFT {ttft_s:.2}s | {speed:.1} tok/s | load {load_s:.2}s]");
        return Ok(());
    }

    eprintln!(
        "Loaded {} (max context {}, {:.2}s). Commands: /clear, /system <text>, /stats, /quit",
        rt.model_name(),
        rt.max_context(),
        load_s,
    );
    run_repl(&rt, &mut messages, &args, thinking, color)
}

fn run_repl(
    rt: &Siphon,
    messages: &mut Vec<ChatMessage>,
    args: &Args,
    thinking: Thinking,
    color: bool,
) -> Result<()> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    let mut total_turns = 0usize;
    let mut total_toks = 0usize;

    loop {
        if color {
            eprint!("\x1b[1;36m>\x1b[0m ");
        } else {
            eprint!("> ");
        }
        let _ = io::stderr().flush();
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            eprintln!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        if input == "/clear" {
            messages.retain(|m| m.role == "system");
            eprintln!("[conversation cleared]");
            continue;
        }
        if let Some(sys_text) = input.strip_prefix("/system ") {
            messages.retain(|m| m.role != "system");
            messages.insert(0, ChatMessage::system(sys_text.trim()));
            eprintln!("[system prompt updated]");
            continue;
        }
        if input == "/stats" {
            eprintln!(
                "[model: {} | turns: {} | total generated: {} tok | max context: {} | default effort: {}]",
                rt.model_name(),
                total_turns,
                total_toks,
                rt.max_context(),
                DEFAULT_EFFORT,
            );
            continue;
        }

        messages.push(ChatMessage::user(input));
        match run_turn(rt, messages, args, thinking, color) {
            Ok((reply, n_gen, ttft_s, speed)) => {
                messages.push(ChatMessage::assistant(reply));
                total_turns += 1;
                total_toks += n_gen;
                eprintln!("[{n_gen} tok | TTFT {ttft_s:.2}s | {speed:.1} tok/s]");
            }
            Err(err) => {
                messages.pop();
                eprintln!("error: {err:#}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_parses_interactive_and_oneshot_flags() {
        let m1 = command()
            .try_get_matches_from(["run", "/tmp/model"])
            .expect("interactive run");
        let a1 = Args::from_arg_matches(&m1).expect("Args");
        assert_eq!(a1.model_dir, PathBuf::from("/tmp/model"));
        assert!(a1.prompt.is_none());
        assert_eq!(a1.spec, "auto");

        let m2 = command()
            .try_get_matches_from([
                "run",
                "/tmp/model",
                "Explain Metal 4",
                "--spec",
                "none",
                "--temp",
                "0.0",
                "--max-tokens",
                "256",
                "--no-thinking",
            ])
            .expect("one-shot run");
        let a2 = Args::from_arg_matches(&m2).expect("Args");
        assert_eq!(a2.prompt.as_deref(), Some("Explain Metal 4"));
        assert_eq!(a2.spec, "none");
        assert_eq!(a2.temp, Some(0.0));
        assert_eq!(a2.max_tokens, 256);
        assert!(a2.no_thinking);
    }
}
