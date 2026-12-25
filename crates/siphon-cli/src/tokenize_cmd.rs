//! `siphon tokenize <MODEL_DIR_OR_URL>`: fast (< 0.2s) tokenizer and chat-template inspection
//! with zero weight loading and automatic BPE-split template marker detection.

use std::path::PathBuf;

use anyhow::{Context as _, Result};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint, value_parser};
use serde::Serialize;
use serde_json::json;

use crate::serve::chat::{
    ChatProtocol, DEFAULT_EFFORT, Ending, GenericChatTemplate, Thinking, Vocab,
};

/// Builds the clap command definition for `siphon tokenize`.
pub(crate) fn command() -> Command {
    Command::new("tokenize")
        .about("Inspect tokenizer chat framing, token IDs, and special markers without loading weights")
        .args_override_self(true)
        .arg(
            Arg::new("model_dir")
                .value_name("MODEL_DIR_OR_URL")
                .value_hint(ValueHint::DirPath)
                .value_parser(value_parser!(PathBuf))
                .help("Local checkpoint directory or http://host:port URL")
                .required(true),
        )
        .arg(
            Arg::new("prompt")
                .long("prompt")
                .value_name("TEXT")
                .default_value("What is 2 + 2?")
                .help("User prompt text (or raw text when --raw is set)"),
        )
        .arg(
            Arg::new("system")
                .long("system")
                .value_name("TEXT")
                .help("Optional system prompt message"),
        )
        .arg(
            Arg::new("reasoning_effort")
                .long("reasoning-effort")
                .value_name("LEVEL")
                .default_value("high")
                .value_parser(["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"])
                .help("Reasoning effort level for chat templates"),
        )
        .arg(
            Arg::new("raw")
                .long("raw")
                .action(ArgAction::SetTrue)
                .help("Encode with plain vocab.encode() without chat template framing"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("Emit structured JSON output"),
        )
}

/// Human-readable description of a detected [`ChatProtocol`].
#[must_use]
pub(crate) fn protocol_description(protocol: ChatProtocol) -> String {
    match protocol {
        ChatProtocol::Inkling(_) => "Inkling 2".to_owned(),
        ChatProtocol::ChatMl(c) => format!(
            "ChatML (xml_tools={}, effort_prompt={}, think_newline={})",
            c.xml_tool_calls, c.reasoning_effort_prompt, c.think_newline
        ),
        ChatProtocol::Llama3(_) => "Llama 3 Instruct".to_owned(),
        ChatProtocol::Gemma(_) => "Gemma Instruct".to_owned(),
        ChatProtocol::DeepSeek(d) => format!(
            "DeepSeek (think={}, dsml={})",
            d.think_start.is_some(),
            d.dsml_marker.is_some()
        ),
        ChatProtocol::Mistral5(_) => "Mistral 5 (Tekken v15)".to_owned(),
        ChatProtocol::MuseGlimmer(_) => "Muse Glimmer 1.5".to_owned(),
        ChatProtocol::Generic(g) => {
            let tmpl = match g.template {
                GenericChatTemplate::Plain => "Plain",
                GenericChatTemplate::ChatMl => "ChatML-text",
                GenericChatTemplate::Llama3 => "Llama3-text",
                GenericChatTemplate::Gemma => "Gemma-text",
                GenericChatTemplate::MistralInst => "MistralInst-text",
                GenericChatTemplate::Hy41 => "Hy41",
            };
            format!("Generic ({tmpl})")
        }
    }
}

/// Returns `true` if `id` is marked special in the tokenizer OR is a structural control token
/// for the detected [`ChatProtocol`] (some HF checkpoints mark markers like `<｜User｜>` with
/// `"special": false` even though they are dedicated structural tokens).
#[must_use]
pub(crate) fn is_protocol_special(vocab: &Vocab, id: u32) -> bool {
    if vocab.is_special(id) {
        return true;
    }
    match vocab.protocol {
        ChatProtocol::Inkling(s) => [
            s.endoftext,
            s.message_user,
            s.message_model,
            s.message_system,
            s.message_tool,
            s.content_text,
            s.content_thinking,
            s.content_xml,
            s.content_invoke_tool_json,
            s.content_invoke_tool_text,
            s.content_tool_error,
            s.content_model_end_sampling,
            s.end_message,
        ]
        .contains(&id),
        ChatProtocol::ChatMl(c) => {
            id == c.im_start
                || id == c.im_end
                || c.endoftext == Some(id)
                || c.think_start == Some(id)
                || c.think_end == Some(id)
                || c.tool_call_start == Some(id)
                || c.tool_call_end == Some(id)
        }
        ChatProtocol::Llama3(l) => {
            id == l.begin_of_text
                || id == l.start_header_id
                || id == l.end_header_id
                || id == l.eot_id
                || l.end_of_text == Some(id)
        }
        ChatProtocol::Gemma(g) => {
            id == g.start_of_turn || id == g.end_of_turn || g.bos == Some(id) || g.eos == Some(id)
        }
        ChatProtocol::DeepSeek(d) => {
            id == d.eos
                || id == d.user
                || id == d.assistant
                || d.bos == Some(id)
                || d.think_start == Some(id)
                || d.think_end == Some(id)
                || d.tool_calls_begin == Some(id)
                || d.tool_calls_end == Some(id)
                || d.tool_call_begin == Some(id)
                || d.tool_call_end == Some(id)
                || d.tool_outputs_begin == Some(id)
                || d.tool_outputs_end == Some(id)
                || d.tool_output_begin == Some(id)
                || d.tool_output_end == Some(id)
                || d.tool_sep == Some(id)
                || d.dsml_marker == Some(id)
                || d.dsml_open == Some(id)
                || d.dsml_close == Some(id)
        }
        ChatProtocol::Mistral5(m) => [
            m.bos,
            m.eos,
            m.inst_start,
            m.inst_end,
            m.available_tools_start,
            m.available_tools_end,
            m.tool_results_start,
            m.tool_results_end,
            m.tool_calls,
            m.args,
            m.call_id,
            m.system_start,
            m.system_end,
            m.think_start,
            m.think_end,
            m.model_settings_start,
            m.model_settings_end,
        ]
        .contains(&id),
        ChatProtocol::MuseGlimmer(m) => {
            id == m.begin_of_text
                || id == m.start
                || id == m.message
                || id == m.eot
                || id == m.eom
                || m.end_of_text == Some(id)
        }
        ChatProtocol::Generic(g) => {
            id == g.eos
                || g.bos == Some(id)
                || g.think_start == Some(id)
                || g.think_end == Some(id)
                || g.hy_start == Some(id)
                || g.hy_middle == Some(id)
                || g.hy_reasoning_mode == Some(id)
        }
    }
}

/// A detected template marker (`<｜...｜>` or `<|...|>`) that was accidentally BPE-split
/// across multiple tokens instead of emitted as a single special token ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct SplitMarkerWarning {
    pub marker: String,
    pub start_idx: usize,
    pub end_idx: usize,
    pub token_ids: Vec<u32>,
    pub pieces: Vec<String>,
}

/// One row of the `siphon tokenize` token table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct TokenRow {
    pub idx: usize,
    pub id: u32,
    pub special: bool,
    pub text: String,
}

/// Stop token entry with decoded label.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct StopTokenInfo {
    pub id: u32,
    pub text: String,
}

/// Full structured report produced by [`tokenize_vocab`].
#[derive(Debug, Clone, Serialize)]
pub(crate) struct TokenizeReport {
    pub protocol: String,
    pub vocab_size: usize,
    pub mode: String,
    pub token_count: usize,
    pub stop_ids: Vec<StopTokenInfo>,
    pub tokens: Vec<TokenRow>,
    pub split_marker_warnings: Vec<SplitMarkerWarning>,
}

/// Finds the first occurrence of `needle` inside `haystack`.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Scans `ids` for any `<｜` or `<|` template marker (and its closing `｜>` / `|>` when present)
/// whose raw UTF-8 byte sequence spans more than one token (including multi-byte UTF-8 characters
/// like `｜` split across byte-level BPE tokens).
#[must_use]
pub(crate) fn detect_split_template_markers(vocab: &Vocab, ids: &[u32]) -> Vec<SplitMarkerWarning> {
    const OPEN_FW: &[u8] = "<｜".as_bytes();
    const CLOSE_FW: &[u8] = "｜>".as_bytes();
    const OPEN_ASCII: &[u8] = b"<|";
    const CLOSE_ASCII: &[u8] = b"|>";

    let mut full_bytes: Vec<u8> = Vec::new();
    let mut spans: Vec<(usize, usize, String)> = Vec::with_capacity(ids.len());
    for &id in ids {
        let start = full_bytes.len();
        if let Some(raw) = vocab.byte_token(id) {
            full_bytes.extend_from_slice(raw);
            let piece = String::from_utf8_lossy(raw).into_owned();
            spans.push((start, full_bytes.len(), piece));
        } else {
            let piece = vocab.decode(&[id]);
            full_bytes.extend_from_slice(piece.as_bytes());
            spans.push((start, full_bytes.len(), piece));
        }
    }
    if spans.is_empty() {
        return Vec::new();
    }

    let find_tok = |byte_pos: usize| -> usize {
        spans
            .iter()
            .position(|(s, e, _)| *s <= byte_pos && byte_pos < *e)
            .unwrap_or_else(|| spans.len().saturating_sub(1))
    };

    let mut warnings = Vec::new();
    let mut cursor = 0usize;
    while cursor < full_bytes.len() {
        let rest = &full_bytes[cursor..];
        let next_fullwidth = find_subslice(rest, OPEN_FW);
        let next_ascii = find_subslice(rest, OPEN_ASCII);
        let (rel_pos, open_pat, close_pat) = match (next_fullwidth, next_ascii) {
            (Some(a), Some(b)) if a <= b => (a, OPEN_FW, CLOSE_FW),
            (_, Some(b)) => (b, OPEN_ASCII, CLOSE_ASCII),
            (Some(a), None) => (a, OPEN_FW, CLOSE_FW),
            (None, None) => break,
        };
        let abs_start = cursor + rel_pos;
        let after_open = abs_start + open_pat.len();
        let search_tail = &full_bytes[after_open..];
        let max_close_window = search_tail
            .iter()
            .take(96)
            .position(|&b| b == b'\n' || b == b'\r')
            .unwrap_or_else(|| search_tail.len().min(96));
        let window = &search_tail[..max_close_window];
        let abs_end = if let Some(close_rel) = find_subslice(window, close_pat) {
            after_open + close_rel + close_pat.len()
        } else {
            after_open
        };

        let first_tok = find_tok(abs_start);
        let last_tok = find_tok(abs_end.saturating_sub(1));
        if first_tok != last_tok {
            let marker = String::from_utf8_lossy(&full_bytes[abs_start..abs_end]).into_owned();
            let pieces: Vec<String> = spans[first_tok..=last_tok]
                .iter()
                .map(|(_, _, p)| p.clone())
                .collect();
            // DeepSeek-V4.1 intentionally emits DSML tags as `<` + `｜DSML｜` (dedicated token).
            let is_intentional_dsml = open_pat == OPEN_FW
                && pieces.len() == 2
                && pieces[0] == "<"
                && pieces[1] == "｜DSML｜";
            if !is_intentional_dsml {
                warnings.push(SplitMarkerWarning {
                    marker,
                    start_idx: first_tok,
                    end_idx: last_tok,
                    token_ids: ids[first_tok..=last_tok].to_vec(),
                    pieces,
                });
            }
        }
        cursor = abs_end.max(abs_start + 1);
    }
    warnings
}

fn resolve_effort_and_thinking(level: &str) -> (f64, Thinking) {
    match level {
        "none" | "off" => (0.0, Thinking::Off),
        "minimal" => (0.1, Thinking::Effort(0.1)),
        "low" => (0.2, Thinking::Effort(0.2)),
        "medium" => (0.7, Thinking::Effort(0.7)),
        "xhigh" | "max" => (0.99, Thinking::Effort(0.99)),
        _ => (DEFAULT_EFFORT, Thinking::Effort(DEFAULT_EFFORT)),
    }
}

/// Tokenizes `prompt` (with optional `system`, `reasoning_effort`, or `--raw`) using `vocab`
/// and produces a structured [`TokenizeReport`].
pub(crate) fn tokenize_vocab(
    vocab: &Vocab,
    prompt: &str,
    system: Option<&str>,
    reasoning_effort: &str,
    raw: bool,
) -> Result<TokenizeReport> {
    let (ids, mode) = if raw {
        (vocab.encode(prompt), "raw".to_owned())
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = system {
            msgs.push(json!({"role": "system", "content": sys}));
        }
        msgs.push(json!({"role": "user", "content": prompt}));
        let (effort, thinking) = resolve_effort_and_thinking(reasoning_effort);
        let ending = thinking.ending_for(vocab.protocol, Ending::Generate, &[]);
        let rendered = vocab
            .render_to(&msgs, &[], effort, &ending)
            .map_err(|e| anyhow::anyhow!("rendering chat prompt: {e:?}"))?;
        (
            rendered,
            format!("chat (reasoning_effort={reasoning_effort})"),
        )
    };

    let stop_ids = vocab
        .stop_ids()
        .into_iter()
        .map(|id| StopTokenInfo {
            id,
            text: vocab.decode(&[id]),
        })
        .collect();

    let tokens = ids
        .iter()
        .enumerate()
        .map(|(idx, &id)| TokenRow {
            idx,
            id,
            special: is_protocol_special(vocab, id),
            text: vocab.decode(&[id]),
        })
        .collect();

    let split_marker_warnings = detect_split_template_markers(vocab, &ids);

    Ok(TokenizeReport {
        protocol: protocol_description(vocab.protocol),
        vocab_size: vocab.len(),
        mode,
        token_count: ids.len(),
        stop_ids,
        tokens,
        split_marker_warnings,
    })
}

/// Executes `siphon tokenize`.
pub(crate) fn run(mut matches: ArgMatches) -> Result<()> {
    let dir = matches
        .remove_one::<PathBuf>("model_dir")
        .expect("model_dir is required");
    let prompt = matches
        .remove_one::<String>("prompt")
        .unwrap_or_else(|| "What is 2 + 2?".to_owned());
    let system = matches.remove_one::<String>("system");
    let reasoning_effort = matches
        .remove_one::<String>("reasoning_effort")
        .unwrap_or_else(|| "high".to_owned());
    let raw = matches.get_flag("raw");
    let as_json = matches.get_flag("json");

    let vocab =
        Vocab::load(&dir).with_context(|| format!("loading tokenizer from {}", dir.display()))?;
    let report = tokenize_vocab(&vocab, &prompt, system.as_deref(), &reasoning_effort, raw)?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Model:    {}", dir.display());
    println!("Protocol: {}", report.protocol);
    println!("Vocab:    {} tokens", report.vocab_size);
    println!("Mode:     {}", report.mode);
    println!("Tokens:   {}", report.token_count);
    let stop_summary: Vec<String> = report
        .stop_ids
        .iter()
        .map(|s| format!("{} ({:?})", s.id, s.text))
        .collect();
    println!("Stop IDs: [{}]", stop_summary.join(", "));
    println!();
    println!("{:>5}  {:>8}  {:<9}  text", "idx", "id", "flag");
    println!("{}", "-".repeat(52));
    for row in &report.tokens {
        let flag = if row.special { "[SPECIAL]" } else { "" };
        println!("{:>5}  {:>8}  {:<9}  {:?}", row.idx, row.id, flag, row.text);
    }

    if !report.split_marker_warnings.is_empty() {
        eprintln!(
            "\nWARNING: detected {} BPE-split template marker(s)!",
            report.split_marker_warnings.len()
        );
        for w in &report.split_marker_warnings {
            eprintln!(
                "  - marker {:?} split across tokens [{}..={}] (ids={:?}, pieces={:?})",
                w.marker, w.start_idx, w.end_idx, w.token_ids, w.pieces
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        AddedToken, Tokenizer,
        models::bpe::{BPE, Vocab as BpeVocab},
        pre_tokenizers::byte_level::ByteLevel,
    };

    fn make_byte_vocab_with_specials(specials: &[&str], model_type: Option<&str>) -> Vocab {
        let mut map = BpeVocab::default();
        let alphabet = ByteLevel::alphabet();
        let mut sorted: Vec<char> = alphabet.into_iter().collect();
        sorted.sort_unstable();
        for (i, ch) in sorted.into_iter().enumerate() {
            map.insert(ch.to_string(), i as u32);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(map, Vec::new())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        let bl = ByteLevel::default().add_prefix_space(false);
        tok.with_pre_tokenizer(Some(bl));
        tok.with_decoder(Some(bl));
        let added: Vec<AddedToken> = specials
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        let _ = tok.add_special_tokens(added);
        Vocab::from_tokenizer_with_hints(tok, None, model_type).unwrap()
    }

    #[test]
    fn tokenize_cmd_parses_flags_and_detects_bpe_split_markers() {
        let m = command()
            .try_get_matches_from([
                "tokenize",
                "http://10.99.0.2:18088",
                "--prompt",
                "Hello",
                "--system",
                "Be brief.",
                "--reasoning-effort",
                "none",
                "--json",
            ])
            .expect("tokenize CLI flags should parse");
        assert_eq!(
            m.get_one::<PathBuf>("model_dir"),
            Some(&PathBuf::from("http://10.99.0.2:18088"))
        );
        assert_eq!(
            m.get_one::<String>("prompt").map(String::as_str),
            Some("Hello")
        );
        assert_eq!(
            m.get_one::<String>("system").map(String::as_str),
            Some("Be brief.")
        );
        assert_eq!(
            m.get_one::<String>("reasoning_effort").map(String::as_str),
            Some("none")
        );
        assert!(m.get_flag("json"));
        assert!(!m.get_flag("raw"));

        // ChatML prompt should produce zero split-marker warnings.
        let chatml = make_byte_vocab_with_specials(
            &[
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
            ],
            Some("qwen3"),
        );
        let ok_rep = tokenize_vocab(&chatml, "Hi", Some("Sys"), "high", false).unwrap();
        assert_eq!(ok_rep.split_marker_warnings, Vec::new());
        assert!(
            ok_rep
                .tokens
                .iter()
                .any(|t| t.special && t.text == "<|im_start|>")
        );
        assert!(ok_rep.protocol.starts_with("ChatML"));

        // Raw encoding of a `<|im_start|>` literal splits it into individual bytes -> flagged loudly!
        let bad_rep = tokenize_vocab(&chatml, "<|im_start|>hi", None, "high", true).unwrap();
        assert_eq!(bad_rep.split_marker_warnings.len(), 1);
        assert_eq!(bad_rep.split_marker_warnings[0].marker, "<|im_start|>");

        // Raw encoding of a `<｜hy_start:opensource｜>` literal is also caught!
        let bad_hy =
            tokenize_vocab(&chatml, "<｜hy_start:opensource｜>user", None, "high", true).unwrap();
        assert_eq!(bad_hy.split_marker_warnings.len(), 1);
        assert_eq!(
            bad_hy.split_marker_warnings[0].marker,
            "<｜hy_start:opensource｜>"
        );
    }
}
