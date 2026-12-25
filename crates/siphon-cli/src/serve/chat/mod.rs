//! Chat prompt rendering: OpenAI-style messages to token ids across supported protocols
//! (Inkling 2, ChatML / Qwen 3 & 4, and Llama 3 Instruct).
//!
//! For Inkling checkpoints, rendering follows `chat_template.jinja`, with two adjustments:
//! the `developer` role maps to a system message, and a tool call's `arguments` may be a
//! JSON string as OpenAI clients send them. Text is encoded with special tokens disabled
//! and every marker is pushed as its id, so user text cannot forge structural delimiters.

mod codec;
mod messages;
mod protocols;
#[cfg(test)]
pub(crate) mod tests;

use std::{collections::HashMap, path::Path, sync::Mutex};

use anyhow::Context as _;
use serde_json::Value;
use siphon::TekkenTokenizer;
use tokenizers::Tokenizer;

use crate::serve::{
    invalid::{InvalidRequest, one_of},
    vision::{Collector, PromptImage, Vision},
};

pub use self::messages::{
    canonical_json, effort, request_thinking, request_thinking_with_default, tool_function_name,
};
use self::{
    codec::{ByteTable, ENCODE_CACHE_MIN_BYTES, EncodeCache},
    messages::{Part, effort_text, non_empty, parts, tool_name, validate_tool_ending},
};

/// The roles a chat message may have.
const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

/// Special tokens for ChatML-family models (`<|im_start|>` / `<|im_end|>`, with optional
/// `<think>` and `<tool_call>` tags — covers Qwen 2.5, Qwen 3, Qwen 4, Nemotron-H, and generic ChatML).
#[derive(Clone, Copy, Debug)]
pub struct ChatMlSpecial {
    pub endoftext: Option<u32>,
    pub im_start: u32,
    pub im_end: u32,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
    pub tool_call_start: Option<u32>,
    pub tool_call_end: Option<u32>,
    /// True for Qwen 4 / Qwen3-Coder XML tool calls (`<function=name><parameter=k>v</parameter></function>`).
    pub xml_tool_calls: bool,
    /// True when the checkpoint's ChatML template emits a leading
    /// `Reasoning effort is set to {off|low|high|xhigh}.` system block (Qwen 4).
    pub reasoning_effort_prompt: bool,
    /// True when `<think>` in the assistant generation prompt is followed by `\n`
    /// (`<|im_start|>assistant\n<think>\n`, e.g. Nemotron-H / Qwen 3).
    pub think_newline: bool,
}

/// Special tokens for Meta Llama 3 / 3.1 / 3.2 / 3.3 Instruct models.
#[derive(Clone, Copy, Debug)]
pub struct Llama3Special {
    pub begin_of_text: u32,
    pub start_header_id: u32,
    pub end_header_id: u32,
    pub eot_id: u32,
    pub end_of_text: Option<u32>,
}

/// Special tokens for Google Gemma 2 / Gemma 3 Instruct models.
#[derive(Clone, Copy, Debug)]
pub struct GemmaSpecial {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub start_of_turn: u32,
    pub end_of_turn: u32,
}

/// Special tokens for DeepSeek V2 / V3 / R1 / V4.1 chat models.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeekSpecial {
    pub bos: Option<u32>,
    pub eos: u32,
    pub user: u32,
    pub assistant: u32,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
    pub tool_calls_begin: Option<u32>,
    pub tool_calls_end: Option<u32>,
    pub tool_call_begin: Option<u32>,
    pub tool_call_end: Option<u32>,
    pub tool_outputs_begin: Option<u32>,
    pub tool_outputs_end: Option<u32>,
    pub tool_output_begin: Option<u32>,
    pub tool_output_end: Option<u32>,
    pub tool_sep: Option<u32>,
    pub dsml_marker: Option<u32>,
    pub dsml_open: Option<u32>,
    pub dsml_close: Option<u32>,
}

/// Special tokens for Mistral 5 (`NemoChonk`) Tekken v15 checkpoints.
#[derive(Clone, Copy, Debug)]
pub struct Mistral5Special {
    pub bos: u32,
    pub eos: u32,
    pub inst_start: u32,
    pub inst_end: u32,
    pub available_tools_start: u32,
    pub available_tools_end: u32,
    pub tool_results_start: u32,
    pub tool_results_end: u32,
    pub tool_calls: u32,
    pub args: u32,
    pub call_id: u32,
    pub system_start: u32,
    pub system_end: u32,
    pub think_start: u32,
    pub think_end: u32,
    pub model_settings_start: u32,
    pub model_settings_end: u32,
}

/// Special tokens for Meta Muse Glimmer 1.5 (`<|begin_of_text|>`, `<|start|>`, `<|message|>`, `<|eot|>`, `<|eom|>`).
#[derive(Clone, Copy, Debug)]
pub struct MuseGlimmerSpecial {
    pub begin_of_text: u32,
    pub end_of_text: Option<u32>,
    pub start: u32,
    pub message: u32,
    pub eot: u32,
    pub eom: u32,
}

/// Generic HF chat template fallback family auto-selected from `tokenizer_config.json`
/// and `config.json` `model_type` when no bespoke special-token protocol is registered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GenericChatTemplate {
    /// Plain `Role: content\n` fallback framing.
    #[default]
    Plain,
    /// ChatML text framing (`<|im_start|>role\n...<|im_end|>\n`).
    ChatMl,
    /// Llama 3 Instruct header framing (`<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`).
    Llama3,
    /// Gemma 2 / 3 turn framing (`<start_of_turn>role\n...<end_of_turn>\n`).
    Gemma,
    /// Mistral Instruct `[INST] ... [/INST]` framing.
    MistralInst,
    /// Tencent `Hy4.1-flash` (`<｜hy_start:opensource｜>role<｜hy_middle:opensource｜>...<｜hy_end:opensource｜>`) framing.
    Hy41,
}

impl GenericChatTemplate {
    /// Infers the most appropriate generic HF chat template family from optional
    /// `tokenizer_config.json` contents and `config.json` `model_type`.
    #[must_use]
    pub fn detect(tokenizer_config_json: Option<&str>, model_type: Option<&str>) -> Self {
        if let Some(raw) = tokenizer_config_json
            && let Ok(val) = serde_json::from_str::<Value>(raw)
            && let Some(tmpl) = val.get("chat_template").and_then(Value::as_str)
        {
            if tmpl.contains("<|im_start|>") {
                return Self::ChatMl;
            }
            if tmpl.contains("<|start_header_id|>") {
                return Self::Llama3;
            }
            if tmpl.contains("<start_of_turn>") {
                return Self::Gemma;
            }
            if tmpl.contains("[INST]") {
                return Self::MistralInst;
            }
        }
        if let Some(mt) = model_type {
            let lower = mt.to_ascii_lowercase();
            if lower.starts_with("qwen") || lower == "nemotron_h" {
                return Self::ChatMl;
            }
            if lower.starts_with("llama") || lower.starts_with("mllama") {
                return Self::Llama3;
            }
            if lower.starts_with("gemma") {
                return Self::Gemma;
            }
            if lower.starts_with("mistral") || lower.starts_with("mixtral") {
                return Self::MistralInst;
            }
            if lower.starts_with("hy_v4") {
                return Self::Hy41;
            }
        }
        Self::Plain
    }
}

/// Generic fallback special tokens for checkpoints without a recognized chat framing.
#[derive(Clone, Copy, Debug)]
pub struct GenericSpecial {
    pub bos: Option<u32>,
    pub eos: u32,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
    pub hy_start: Option<u32>,
    pub hy_middle: Option<u32>,
    pub hy_reasoning_mode: Option<u32>,
    pub template: GenericChatTemplate,
}

/// Detected chat framing and output-parsing protocol for a checkpoint's tokenizer.
#[derive(Clone, Copy, Debug)]
pub enum ChatProtocol {
    /// Thinking Machines Lab Inkling 2 (`<|message_model|>`, `<|content_*|>`, `<|end_message|>`).
    Inkling(Special),
    /// ChatML (`<|im_start|>` / `<|im_end|>`) with optional `<think>` and `<tool_call>` markers.
    ChatMl(ChatMlSpecial),
    /// Meta Llama 3 Instruct (`<|begin_of_text|>` / `<|start_header_id|>` / `<|eot_id|>`).
    Llama3(Llama3Special),
    /// Google Gemma 2 / 3 Instruct (`<start_of_turn>` / `<end_of_turn>`).
    Gemma(GemmaSpecial),
    /// DeepSeek V2 / V3 / R1 (`<｜User｜>` / `<｜Assistant｜>` / `<｜end▁of▁sentence｜>`).
    DeepSeek(DeepSeekSpecial),
    /// Mistral 5 (`NemoChonk`) Tekken v15 (`[INST]`, `[SYSTEM_PROMPT]`, `[THINK]`, `[MODEL_SETTINGS]`).
    Mistral5(Mistral5Special),
    /// Meta Muse Glimmer 1.5 (`<|start|>`, `<|message|>`, `<|eot|>`, `<|eom|>`).
    MuseGlimmer(MuseGlimmerSpecial),
    /// Fallback plain text framing using the tokenizer's EOS token.
    Generic(GenericSpecial),
}

/// Ids of the special tokens that frame Inkling messages.
#[derive(Clone, Copy, Debug, Default)]
pub struct Special {
    pub endoftext: u32,
    pub message_user: u32,
    pub message_model: u32,
    pub message_system: u32,
    pub message_tool: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub content_xml: u32,
    pub content_invoke_tool_json: u32,
    pub content_invoke_tool_text: u32,
    pub content_tool_error: u32,
    pub content_model_end_sampling: u32,
    pub end_message: u32,
}

/// How a rendered prompt ends, and so where generation starts.
#[derive(Clone, Copy, Debug)]
pub enum Ending<'a> {
    /// A new model message, `<|message_model|>`, as `add_generation_prompt` adds.
    Generate,
    /// A thinking block of [`OFF_THOUGHT`], then a new model message, so the model answers
    /// without thinking. See [`Thinking::Off`].
    Answer,
    /// No generation prompt, for counting a conversation's tokens.
    Bare,
    /// The final assistant message's last text block left open, as vLLM's
    /// `continue_final_message` does.
    Continue,
    /// A model message that calls the named tool, opened up to its JSON payload.
    Call(&'a str),
    /// A model message that calls a tool, opened up to its payload without the tool's name
    /// in its header, so that the model names the tool in the payload.
    AnyCall,
}

enum TokenizerBackend {
    Hf(Box<Tokenizer>),
    Tekken(Box<TekkenTokenizer>),
}

/// The checkpoint's tokenizer and its special tokens.
pub struct Vocab {
    tokenizer: TokenizerBackend,
    /// Detected chat framing and output-parsing protocol.
    pub protocol: ChatProtocol,
    /// Inkling special tokens (populated for Inkling tokenizers; kept for unit tests).
    #[cfg(test)]
    pub special: Special,
    /// Every special token's id, sorted.
    specials: Vec<u32>,
    /// Inclusive bounds of `specials`, for O(1) rejection of non-special ids.
    special_min: u32,
    special_max: u32,
    /// Additional EOS stop token IDs parsed from `config.json` (`eos_token_id` scalar or array).
    extra_stop_ids: Vec<u32>,
    /// Precomputed byte table for O(1) decoding with `ByteLevel` tokenizers.
    byte_table: Option<ByteTable>,
    /// Bounded exact-match LRU cache for large repeated prompt segments.
    encode_cache: Mutex<EncodeCache>,
    /// Image input, with `--vision`.
    vision: Option<Vision>,
}

/// A rendered prompt and its images, in prompt order.
#[derive(Debug)]
pub struct Rendered {
    pub ids: Vec<u32>,
    pub images: Vec<PromptImage>,
}

/// `chat_template.jinja`'s named thinking efforts.
const EFFORTS: [(&str, f64); 7] = [
    ("none", 0.0),
    ("minimal", 0.1),
    ("low", 0.2),
    ("medium", 0.7),
    ("high", 0.9),
    ("xhigh", 0.99),
    ("max", 0.99),
];

/// The thinking effort when a request names none, as in `chat_template.jinja`.
pub const DEFAULT_EFFORT: f64 = 0.9;

/// The thought a prompt gives the model when thinking is off. The model ends its own short
/// thinking blocks at effort 0 with these words. An empty thinking block does not work: the
/// model opens a second one and thinks there.
pub const OFF_THOUGHT: &str = "Respond directly.";

/// How much a request lets the model think.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Thinking {
    /// The template's thinking effort in [0, 0.99]. Even effort 0 writes a short thinking
    /// block.
    Effort(f64),
    /// No thinking: effort 0, and a request without tools ends its prompt with a thinking
    /// block of [`OFF_THOUGHT`], so the model answers at once.
    Off,
}

impl Thinking {
    /// The effort the system block states.
    #[must_use]
    pub fn effort(self) -> f64 {
        match self {
            Self::Effort(effort) => effort,
            Self::Off => 0.0,
        }
    }

    /// `ending` for a request with `tools` on `protocol`.
    ///
    /// On Inkling, a request with tools keeps effort 0's own thinking because Inkling
    /// decides on a tool call there. On ChatML / Qwen 4 and other protocols, `Thinking::Off`
    /// always maps `Ending::Generate` to `Ending::Answer` (`<think></think>`).
    #[must_use]
    pub fn ending_for<'a>(
        self,
        protocol: ChatProtocol,
        ending: Ending<'a>,
        tools: &[Value],
    ) -> Ending<'a> {
        match (self, ending) {
            (Self::Off, Ending::Generate)
                if !matches!(
                    protocol,
                    ChatProtocol::Inkling(_) | ChatProtocol::MuseGlimmer(_)
                ) || tools.is_empty() =>
            {
                Ending::Answer
            }
            (_, ending) => ending,
        }
    }

    /// `ending` for a request with `tools` (Inkling default helper).
    #[must_use]
    pub fn ending<'a>(self, ending: Ending<'a>, tools: &[Value]) -> Ending<'a> {
        match (self, ending) {
            (Self::Off, Ending::Generate) if tools.is_empty() => Ending::Answer,
            (_, ending) => ending,
        }
    }
}

impl Vocab {
    /// Loads `tokenizer.json` (or `tokenizer-compat/tokenizer.json`, or `tekken.json` for
    /// Mistral 5 checkpoints) from the checkpoint folder `dir`.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let (tokenizer, tok_cfg, chat_tmpl_file, cfg_str) =
            if let Some(client) = siphon::http_client::RemoteHttpClient::from_path(dir) {
                let tok_bytes = client
                    .get_optional("tokenizer.json")?
                    .or(client.get_optional("tokenizer-compat/tokenizer.json")?)
                    .ok_or_else(|| {
                        anyhow::anyhow!("remote {} missing tokenizer.json", dir.display())
                    })?;
                let tokenizer = Tokenizer::from_bytes(&tok_bytes)
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .with_context(|| format!("loading remote tokenizer from {}", dir.display()))?;
                let tok_cfg = client
                    .get_optional("tokenizer_config.json")
                    .ok()
                    .flatten()
                    .and_then(|b| String::from_utf8(b).ok());
                let chat_tmpl_file = client
                    .get_optional("chat_template.jinja")
                    .ok()
                    .flatten()
                    .and_then(|b| String::from_utf8(b).ok());
                let cfg_str = client
                    .get_optional("config.json")
                    .ok()
                    .flatten()
                    .and_then(|b| String::from_utf8(b).ok());
                (tokenizer, tok_cfg, chat_tmpl_file, cfg_str)
            } else {
                let primary = dir.join("tokenizer.json");
                let tekken_path = dir.join("tekken.json");
                if !primary.exists() && tekken_path.exists() {
                    let tekken = TekkenTokenizer::load(&tekken_path)?;
                    return Ok(Self::from_tekken(tekken));
                }
                let path = if primary.exists() {
                    primary
                } else {
                    let compat = dir.join("tokenizer-compat").join("tokenizer.json");
                    if compat.exists() { compat } else { primary }
                };
                let tokenizer = Tokenizer::from_file(&path)
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .with_context(|| format!("loading {}", path.display()))?;
                let tok_cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok();
                let chat_tmpl_file = std::fs::read_to_string(dir.join("chat_template.jinja")).ok();
                let cfg_str = std::fs::read_to_string(dir.join("config.json")).ok();
                (tokenizer, tok_cfg, chat_tmpl_file, cfg_str)
            };
        let cfg_val = cfg_str
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok());
        let model_type = cfg_val.as_ref().and_then(|v| {
            v.get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .or_else(|| v.get("model_type"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        });
        let mut vocab = Self::from_tokenizer_with_template(
            tokenizer,
            tok_cfg.as_deref(),
            chat_tmpl_file.as_deref(),
            model_type.as_deref(),
        )?;
        if let Some(v) = cfg_val.as_ref() {
            vocab.extra_stop_ids = extract_config_eos_ids(v);
        }
        if let ChatProtocol::ChatMl(ref mut c) = vocab.protocol
            && (dir.join("encoding_qwen4.py").exists()
                || dir.join("qwen4_detector.py").exists()
                || cfg_str
                    .as_deref()
                    .is_some_and(|cfg| cfg.contains("\"qwen4")))
        {
            c.xml_tool_calls = true;
            c.reasoning_effort_prompt = true;
        }
        Ok(vocab)
    }

    /// Builds a [`Vocab`] from a HuggingFace [`Tokenizer`] using optional `tokenizer_config.json`
    /// and `config.json` `model_type` hints to select the chat template dialect.
    pub fn from_tokenizer_with_hints(
        tokenizer: Tokenizer,
        tokenizer_config_json: Option<&str>,
        model_type: Option<&str>,
    ) -> anyhow::Result<Self> {
        Self::from_tokenizer_with_template(tokenizer, tokenizer_config_json, None, model_type)
    }

    /// Builds a [`Vocab`] from a HuggingFace [`Tokenizer`] using optional `tokenizer_config.json`,
    /// standalone `chat_template.jinja`, and `config.json` `model_type` hints.
    pub fn from_tokenizer_with_template(
        tokenizer: Tokenizer,
        tokenizer_config_json: Option<&str>,
        chat_template_jinja: Option<&str>,
        model_type: Option<&str>,
    ) -> anyhow::Result<Self> {
        let mut vocab = Self::from_tokenizer(tokenizer)?;
        let embedded_tmpl = tokenizer_config_json.and_then(|raw| {
            serde_json::from_str::<Value>(raw).ok().and_then(|v| {
                v.get("chat_template")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
        });
        let tmpl = chat_template_jinja.or(embedded_tmpl.as_deref());

        match vocab.protocol {
            ChatProtocol::Generic(ref mut g) => {
                g.template = GenericChatTemplate::detect(tokenizer_config_json, model_type);
            }
            ChatProtocol::ChatMl(ref mut c) => {
                let lower_mt = model_type.map(str::to_ascii_lowercase);
                let is_qwen4 = lower_mt.as_deref().is_some_and(|m| m.starts_with("qwen4"));
                let is_nemotron_h = lower_mt.as_deref() == Some("nemotron_h");
                let tmpl_effort = tmpl.is_some_and(|t| t.contains("Reasoning effort is set to"));
                if tmpl_effort || is_qwen4 {
                    c.reasoning_effort_prompt = true;
                }
                if is_qwen4 || tmpl.is_some_and(|t| t.contains("<function=")) {
                    c.xml_tool_calls = true;
                }
                if is_nemotron_h
                    || tmpl.is_some_and(|t| t.contains("<think>\n") || t.contains("<think>\\n"))
                {
                    c.think_newline = true;
                    if !tmpl_effort && !is_qwen4 {
                        c.reasoning_effort_prompt = false;
                    }
                }
            }
            _ => {}
        }
        Ok(vocab)
    }

    /// Builds a [`Vocab`] from a loaded Mistral Tekken v15 tokenizer.
    #[must_use]
    pub fn from_tekken(tekken: TekkenTokenizer) -> Self {
        use siphon::tekken::{
            ARGS_ID, AVAILABLE_TOOLS_END_ID, AVAILABLE_TOOLS_START_ID, BOS_ID, CALL_ID_ID, EOS_ID,
            INST_END_ID, INST_START_ID, MODEL_SETTINGS_END_ID, MODEL_SETTINGS_START_ID,
            SYSTEM_END_ID, SYSTEM_START_ID, THINK_END_ID, THINK_START_ID, TOOL_CALLS_ID,
            TOOL_RESULTS_END_ID, TOOL_RESULTS_START_ID,
        };
        let m = Mistral5Special {
            bos: tekken.special_id("<s>").unwrap_or(BOS_ID),
            eos: tekken.special_id("</s>").unwrap_or(EOS_ID),
            inst_start: tekken.special_id("[INST]").unwrap_or(INST_START_ID),
            inst_end: tekken.special_id("[/INST]").unwrap_or(INST_END_ID),
            available_tools_start: tekken
                .special_id("[AVAILABLE_TOOLS]")
                .unwrap_or(AVAILABLE_TOOLS_START_ID),
            available_tools_end: tekken
                .special_id("[/AVAILABLE_TOOLS]")
                .unwrap_or(AVAILABLE_TOOLS_END_ID),
            tool_results_start: tekken
                .special_id("[TOOL_RESULTS]")
                .unwrap_or(TOOL_RESULTS_START_ID),
            tool_results_end: tekken
                .special_id("[/TOOL_RESULTS]")
                .unwrap_or(TOOL_RESULTS_END_ID),
            tool_calls: tekken.special_id("[TOOL_CALLS]").unwrap_or(TOOL_CALLS_ID),
            args: tekken.special_id("[ARGS]").unwrap_or(ARGS_ID),
            call_id: tekken.special_id("[CALL_ID]").unwrap_or(CALL_ID_ID),
            system_start: tekken
                .special_id("[SYSTEM_PROMPT]")
                .unwrap_or(SYSTEM_START_ID),
            system_end: tekken
                .special_id("[/SYSTEM_PROMPT]")
                .unwrap_or(SYSTEM_END_ID),
            think_start: tekken.special_id("[THINK]").unwrap_or(THINK_START_ID),
            think_end: tekken.special_id("[/THINK]").unwrap_or(THINK_END_ID),
            model_settings_start: tekken
                .special_id("[MODEL_SETTINGS]")
                .unwrap_or(MODEL_SETTINGS_START_ID),
            model_settings_end: tekken
                .special_id("[/MODEL_SETTINGS]")
                .unwrap_or(MODEL_SETTINGS_END_ID),
        };
        let num_specials = tekken.num_special_tokens();
        let specials: Vec<u32> = (0..num_specials).collect();
        let special_min = if specials.is_empty() { u32::MAX } else { 0 };
        let special_max = num_specials.saturating_sub(1);
        #[cfg(test)]
        let special = Special {
            endoftext: m.eos,
            content_model_end_sampling: m.eos,
            ..Special::default()
        };
        Self {
            tokenizer: TokenizerBackend::Tekken(Box::new(tekken)),
            protocol: ChatProtocol::Mistral5(m),
            #[cfg(test)]
            special,
            specials,
            special_min,
            special_max,
            extra_stop_ids: Vec::new(),
            byte_table: None,
            encode_cache: Mutex::new(EncodeCache::default()),
            vision: None,
        }
    }

    /// Builds a [`Vocab`] from an already-loaded HuggingFace [`Tokenizer`].
    #[expect(
        clippy::too_many_lines,
        reason = "detects Inkling, ChatML, Llama 3, Gemma, DeepSeek, or Generic special-token tables"
    )]
    pub fn from_tokenizer(mut tokenizer: Tokenizer) -> anyhow::Result<Self> {
        tokenizer.set_encode_special_tokens(true);
        let opt_id = |names: &[&str]| names.iter().find_map(|name| tokenizer.token_to_id(name));
        let id = |names: &[&str]| {
            opt_id(names).with_context(|| format!("the tokenizer has no {}", names[0]))
        };
        let protocol = if tokenizer.token_to_id("<|message_model|>").is_some() {
            ChatProtocol::Inkling(Special {
                endoftext: id(&["<|endoftext|>"])?,
                message_user: id(&["<|message_user|>"])?,
                message_model: id(&["<|message_model|>"])?,
                message_system: id(&["<|message_system|>"])?,
                message_tool: id(&["<|message_tool|>"])?,
                content_text: id(&["<|content_text|>"])?,
                content_thinking: id(&["<|content_thinking|>"])?,
                content_xml: id(&["<|content_xml|>", "<|unused_200024|>"])?,
                content_invoke_tool_json: id(&["<|content_invoke_tool_json|>"])?,
                content_invoke_tool_text: id(&["<|content_invoke_tool_text|>"])?,
                content_tool_error: id(&["<|content_tool_error|>"])?,
                content_model_end_sampling: id(&["<|content_model_end_sampling|>"])?,
                end_message: id(&["<|end_message|>"])?,
            })
        } else if tokenizer.token_to_id("<|im_start|>").is_some() {
            let is_qwen4_tok = tokenizer.token_to_id("<tts_pad>").is_some();
            ChatProtocol::ChatMl(ChatMlSpecial {
                endoftext: opt_id(&["<|endoftext|>", "<|end_of_text|>", "</s>"]),
                im_start: id(&["<|im_start|>"])?,
                im_end: id(&["<|im_end|>"])?,
                think_start: opt_id(&["<think>"]),
                think_end: opt_id(&["</think>"]),
                tool_call_start: opt_id(&["<tool_call>"]),
                tool_call_end: opt_id(&["</tool_call>"]),
                xml_tool_calls: is_qwen4_tok,
                reasoning_effort_prompt: is_qwen4_tok,
                think_newline: false,
            })
        } else if tokenizer.token_to_id("<|start|>").is_some()
            && tokenizer.token_to_id("<|message|>").is_some()
            && tokenizer.token_to_id("<|eot|>").is_some()
            && tokenizer.token_to_id("<|eom|>").is_some()
        {
            ChatProtocol::MuseGlimmer(MuseGlimmerSpecial {
                begin_of_text: id(&["<|begin_of_text|>"])?,
                end_of_text: opt_id(&["<|end_of_text|>"]),
                start: id(&["<|start|>"])?,
                message: id(&["<|message|>"])?,
                eot: id(&["<|eot|>"])?,
                eom: id(&["<|eom|>"])?,
            })
        } else if tokenizer.token_to_id("<|start_header_id|>").is_some() {
            ChatProtocol::Llama3(Llama3Special {
                begin_of_text: id(&["<|begin_of_text|>"])?,
                start_header_id: id(&["<|start_header_id|>"])?,
                end_header_id: id(&["<|end_header_id|>"])?,
                eot_id: id(&["<|eot_id|>"])?,
                end_of_text: opt_id(&["<|end_of_text|>"]),
            })
        } else if tokenizer.token_to_id("<start_of_turn>").is_some() {
            ChatProtocol::Gemma(GemmaSpecial {
                bos: opt_id(&["<bos>", "<s>"]),
                eos: opt_id(&["<eos>", "</s>"]),
                start_of_turn: id(&["<start_of_turn>"])?,
                end_of_turn: id(&["<end_of_turn>"])?,
            })
        } else if tokenizer.token_to_id("<｜User｜>").is_some() {
            ChatProtocol::DeepSeek(DeepSeekSpecial {
                bos: opt_id(&["<｜begin▁of▁sentence｜>", "<bos>", "<s>"]),
                eos: id(&["<｜end▁of▁sentence｜>", "<|eos_token|>", "</s>"])?,
                user: id(&["<｜User｜>"])?,
                assistant: id(&["<｜Assistant｜>"])?,
                think_start: opt_id(&["<think>"]),
                think_end: opt_id(&["</think>"]),
                tool_calls_begin: opt_id(&["<｜tool▁calls▁begin｜>"]),
                tool_calls_end: opt_id(&["<｜tool▁calls▁end｜>"]),
                tool_call_begin: opt_id(&["<｜tool▁call▁begin｜>"]),
                tool_call_end: opt_id(&["<｜tool▁call▁end｜>"]),
                tool_outputs_begin: opt_id(&["<｜tool▁outputs▁begin｜>"]),
                tool_outputs_end: opt_id(&["<｜tool▁outputs▁end｜>"]),
                tool_output_begin: opt_id(&["<｜tool▁output▁begin｜>"]),
                tool_output_end: opt_id(&["<｜tool▁output▁end｜>"]),
                tool_sep: opt_id(&["<｜tool▁sep｜>"]),
                dsml_marker: opt_id(&["｜DSML｜"]),
                dsml_open: opt_id(&["<dsml:"]),
                dsml_close: opt_id(&["</dsml:"]),
            })
        } else if let Some(eos) = opt_id(&[
            "</s>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<eos>",
            "<|eos_token|>",
            "<｜hy_end:opensource｜>",
        ]) {
            let is_hy41 = tokenizer.token_to_id("<｜hy_end:opensource｜>").is_some();
            ChatProtocol::Generic(GenericSpecial {
                bos: if is_hy41 {
                    None
                } else {
                    opt_id(&["<s>", "<bos>", "<|begin_of_text|>"])
                },
                eos,
                think_start: opt_id(&["<think>", "<think:opensource>"]),
                think_end: opt_id(&["</think>", "</think:opensource>"]),
                hy_start: opt_id(&["<｜hy_start:opensource｜>"]),
                hy_middle: opt_id(&["<｜hy_middle:opensource｜>"]),
                hy_reasoning_mode: opt_id(&["<｜reasoning_mode:opensource｜>"]),
                template: if is_hy41 {
                    GenericChatTemplate::Hy41
                } else {
                    GenericChatTemplate::Plain
                },
            })
        } else {
            anyhow::bail!("unsupported tokenizer: no recognized chat markers or EOS token found");
        };
        #[cfg(test)]
        let special = match protocol {
            ChatProtocol::Inkling(s) => s,
            ChatProtocol::ChatMl(c) => Special {
                endoftext: c.endoftext.unwrap_or(0),
                content_model_end_sampling: c.im_end,
                ..Special::default()
            },
            ChatProtocol::Llama3(l) => Special {
                endoftext: l.end_of_text.unwrap_or(0),
                content_model_end_sampling: l.eot_id,
                ..Special::default()
            },
            ChatProtocol::Gemma(g) => Special {
                endoftext: g.eos.unwrap_or(g.end_of_turn),
                content_model_end_sampling: g.end_of_turn,
                ..Special::default()
            },
            ChatProtocol::DeepSeek(d) => Special {
                endoftext: d.eos,
                content_model_end_sampling: d.eos,
                ..Special::default()
            },
            ChatProtocol::Mistral5(m) => Special {
                endoftext: m.eos,
                content_model_end_sampling: m.eos,
                ..Special::default()
            },
            ChatProtocol::MuseGlimmer(m) => Special {
                endoftext: m.eot,
                content_model_end_sampling: m.eot,
                ..Special::default()
            },
            ChatProtocol::Generic(g) => Special {
                endoftext: g.eos,
                content_model_end_sampling: g.eos,
                ..Special::default()
            },
        };
        let mut specials: Vec<u32> = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| id)
            .collect();
        specials.sort_unstable();
        let special_min = specials.first().copied().unwrap_or(u32::MAX);
        let special_max = specials.last().copied().unwrap_or(0);
        let byte_table = ByteTable::from_tokenizer(&tokenizer);
        Ok(Self {
            tokenizer: TokenizerBackend::Hf(Box::new(tokenizer)),
            protocol,
            #[cfg(test)]
            special,
            specials,
            special_min,
            special_max,
            extra_stop_ids: Vec::new(),
            byte_table,
            encode_cache: Mutex::new(EncodeCache::default()),
            vision: None,
        })
    }

    /// Takes image parts with `vision`; without it they are refused.
    pub fn set_vision(&mut self, vision: Option<Vision>) {
        self.vision = vision;
    }

    pub fn vision(&self) -> Option<&Vision> {
        self.vision.as_ref()
    }

    /// The ids of `text`, with any special-token spelling in it encoded as plain text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_into(text, &mut out);
        out
    }

    /// Appends the ids of `text` to `out`, avoiding a temporary `Vec` allocation.
    pub(crate) fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        if text.len() >= ENCODE_CACHE_MIN_BYTES {
            let hash = EncodeCache::hash_text(text);
            if let Ok(mut cache) = self.encode_cache.lock()
                && cache.get_into(hash, text, out)
            {
                return;
            }
            let ids_vec = self.encode_raw(text);
            out.extend_from_slice(&ids_vec);
            if let Ok(mut cache) = self.encode_cache.lock() {
                cache.insert(hash, text, &ids_vec);
            }
            return;
        }
        let ids_vec = self.encode_raw(text);
        out.extend_from_slice(&ids_vec);
    }

    fn encode_raw(&self, text: &str) -> Vec<u32> {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok
                .encode_fast(text, false)
                .expect("byte-level encoding accepts any text")
                .get_ids()
                .to_vec(),
            TokenizerBackend::Tekken(tok) => tok.encode_text(text),
        }
    }

    /// Raw bytes for one token id on byte-level tokenizers, or `None` for other decoders.
    #[inline]
    pub(crate) fn byte_token(&self, id: u32) -> Option<&[u8]> {
        match &self.tokenizer {
            TokenizerBackend::Hf(_) => self.byte_table.as_ref().map(|table| table.get(id)),
            TokenizerBackend::Tekken(tok) => Some(tok.token_bytes(id).unwrap_or(&[])),
        }
    }

    /// The text of `ids`, special tokens included.
    pub fn decode(&self, ids: &[u32]) -> String {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => {
                if let Some(table) = &self.byte_table {
                    let cap: usize = ids.iter().map(|&id| table.get(id).len()).sum();
                    let mut raw = Vec::with_capacity(cap);
                    for &id in ids {
                        raw.extend_from_slice(table.get(id));
                    }
                    return match String::from_utf8(raw) {
                        Ok(s) => s,
                        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
                    };
                }
                tok.decode(ids, false)
                    .expect("the ids come from this vocabulary")
            }
            TokenizerBackend::Tekken(tok) => tok.decode(ids, false),
        }
    }

    /// Direct HuggingFace tokenizer decode, for tests comparing against the fast byte table.
    #[cfg(test)]
    pub(crate) fn decode_hf(&self, ids: &[u32]) -> String {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok
                .decode(ids, false)
                .expect("the ids come from this vocabulary"),
            TokenizerBackend::Tekken(tok) => tok.decode(ids, false),
        }
    }

    /// Ids in the vocabulary, special tokens included.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.tokenizer {
            TokenizerBackend::Hf(tok) => tok.get_vocab_size(true),
            TokenizerBackend::Tekken(tok) => tok.vocab_size(),
        }
    }

    /// Whether the vocabulary has no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `id` is a special token, which carries no text.
    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        id >= self.special_min && id <= self.special_max && self.specials.binary_search(&id).is_ok()
    }

    /// The `(think_start, think_end)` token ids when the chat protocol uses explicit think tags.
    #[must_use]
    pub fn think_ids(&self) -> Option<(u32, u32)> {
        match self.protocol {
            ChatProtocol::ChatMl(c) => c.think_start.zip(c.think_end),
            ChatProtocol::DeepSeek(d) => d.think_start.zip(d.think_end),
            ChatProtocol::Mistral5(m) => Some((m.think_start, m.think_end)),
            ChatProtocol::Generic(g) => g.think_start.zip(g.think_end),
            ChatProtocol::Inkling(_)
            | ChatProtocol::Llama3(_)
            | ChatProtocol::Gemma(_)
            | ChatProtocol::MuseGlimmer(_) => None,
        }
    }

    /// The ids that end a turn.
    pub fn stop_ids(&self) -> Vec<u32> {
        let mut out = match self.protocol {
            ChatProtocol::Inkling(s) => vec![s.content_model_end_sampling, s.endoftext],
            ChatProtocol::ChatMl(c) => {
                let mut v = vec![c.im_end];
                if let Some(eot) = c.endoftext
                    && eot != c.im_end
                {
                    v.push(eot);
                }
                v
            }
            ChatProtocol::Llama3(l) => {
                let mut v = vec![l.eot_id];
                if let Some(eot) = l.end_of_text
                    && eot != l.eot_id
                {
                    v.push(eot);
                }
                v
            }
            ChatProtocol::Gemma(g) => {
                let mut v = vec![g.end_of_turn];
                if let Some(eos) = g.eos
                    && eos != g.end_of_turn
                {
                    v.push(eos);
                }
                v
            }
            ChatProtocol::DeepSeek(d) => vec![d.eos],
            ChatProtocol::Mistral5(m) => vec![m.eos],
            ChatProtocol::MuseGlimmer(m) => {
                let mut v = vec![m.eot];
                if let Some(eot) = m.end_of_text
                    && eot != m.eot
                {
                    v.push(eot);
                }
                v
            }
            ChatProtocol::Generic(g) => vec![g.eos],
        };
        for &id in &self.extra_stop_ids {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }

    /// The primary end-of-turn token id for this vocabulary.
    pub fn end_turn_id(&self) -> u32 {
        match self.protocol {
            ChatProtocol::Inkling(s) => s.content_model_end_sampling,
            ChatProtocol::ChatMl(c) => c.im_end,
            ChatProtocol::Llama3(l) => l.eot_id,
            ChatProtocol::Gemma(g) => g.end_of_turn,
            ChatProtocol::DeepSeek(d) => d.eos,
            ChatProtocol::Mistral5(m) => m.eos,
            ChatProtocol::MuseGlimmer(m) => m.eot,
            ChatProtocol::Generic(g) => g.eos,
        }
    }

    /// Renders `messages` and `tools` (OpenAI chat format) with the thinking effort
    /// `effort`, ending with the model's message token so generation starts a block.
    pub fn render(
        &self,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
    ) -> Result<Vec<u32>, InvalidRequest> {
        self.render_to(messages, tools, effort, &Ending::Generate)
    }

    /// [`Vocab::render`] with the prompt ending as `ending` says.
    pub fn render_to(
        &self,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
        ending: &Ending<'_>,
    ) -> Result<Vec<u32>, InvalidRequest> {
        Ok(self.render_prompt(messages, tools, effort, ending)?.ids)
    }

    /// [`Vocab::render_to`] that also returns the prompt's images. An image part takes
    /// its message's header, then the ids image preprocessing gives it, where the chat
    /// template puts `<|content_image|><|unused_200054|><|end_message|>`. Without
    /// `--vision`, an image part is refused.
    #[expect(
        clippy::too_many_lines,
        reason = "one pass over the messages, as the template's loop"
    )]
    pub fn render_prompt(
        &self,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        validate_tool_ending(tools, ending)?;
        let s = match self.protocol {
            ChatProtocol::Inkling(s) => s,
            ChatProtocol::ChatMl(c) => {
                return self.render_chatml(c, messages, tools, effort, ending);
            }
            ChatProtocol::Llama3(l) => {
                return self.render_llama3(l, messages, tools, ending);
            }
            ChatProtocol::Gemma(g) => {
                return self.render_gemma(g, messages, tools, ending);
            }
            ChatProtocol::DeepSeek(d) => {
                return self.render_deepseek(d, messages, tools, ending);
            }
            ChatProtocol::Mistral5(m) => {
                return self.render_mistral5(m, messages, tools, effort, ending);
            }
            ChatProtocol::MuseGlimmer(m) => {
                return self.render_muse_glimmer(m, messages, tools, effort, ending);
            }
            ChatProtocol::Generic(g) => {
                return self.render_generic(g, messages, tools, ending);
            }
        };
        let mut images = Collector::new(self.vision.as_ref());
        let continuing = matches!(ending, Ending::Continue);
        if continuing
            && messages
                .last()
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
                != Some("assistant")
        {
            let last = messages
                .last()
                .and_then(|m| m.get("role"))
                .map_or_else(|| "no message".to_owned(), crate::serve::invalid::describe);
            return Err(InvalidRequest::field(
                "continue_final_message",
                format!("needs an assistant message last, but the last role is {last}"),
            ));
        }
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        let mut header = Vec::with_capacity(8);
        // Lazily indexed tool_call_id -> function name map, avoiding O(messages^2) scans.
        let mut tool_names: HashMap<&str, &str> = HashMap::new();
        let block = |ids: &mut Vec<u32>, header: &[u32], kind: u32, text: &str| {
            self.block(s, ids, header, kind, text);
        };
        if !tools.is_empty() {
            self.declare_tools(s, &mut ids, tools)?;
        }
        let effort_block = format!("Thinking effort level: {}", effort_text(effort));
        let mut effort_done = false;
        for (i, message) in messages.iter().enumerate() {
            // The final assistant message, left open for the model to continue.
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role_value = message.get("role").unwrap_or(&Value::Null);
            let bad_role = || {
                at(InvalidRequest::expected(
                    "role",
                    &one_of(&ROLES),
                    role_value,
                ))
            };
            let role = role_value.as_str().ok_or_else(bad_role)?;
            let role_token = match role {
                "user" => s.message_user,
                "assistant" => s.message_model,
                "system" | "developer" => s.message_system,
                "tool" => s.message_tool,
                _ => return Err(bad_role()),
            };
            let assistant = role == "assistant";
            if !effort_done && role_token != s.message_system {
                block(&mut ids, &[s.message_system], s.content_text, &effort_block);
                effort_done = true;
            }
            header.clear();
            header.push(role_token);
            let name = if role == "tool" {
                non_empty(message, "name").or_else(|| {
                    let id = non_empty(message, "tool_call_id")?;
                    tool_names
                        .get(id)
                        .copied()
                        .or_else(|| tool_name(&messages[i + 1..], id))
                })
            } else if assistant {
                non_empty(message, "name")
            } else {
                None
            };
            if let Some(name) = name {
                self.encode_into(name, &mut header);
            }
            let reasoning = if assistant {
                non_empty(message, "reasoning_content").or_else(|| non_empty(message, "reasoning"))
            } else {
                None
            };
            let tool_calls = match message.get("tool_calls") {
                Some(Value::Array(calls)) if assistant => calls.as_slice(),
                None | Some(Value::Null) => &[],
                Some(Value::Array(_)) => {
                    return Err(at(InvalidRequest::field(
                        "tool_calls",
                        format!("only assistant messages make tool calls, not a {role} message"),
                    )));
                }
                Some(other) => {
                    return Err(at(InvalidRequest::expected(
                        "tool_calls",
                        "an array of tool calls",
                        other,
                    )));
                }
            };
            for call in tool_calls {
                if let Some(call_id) = non_empty(call, "id")
                    && let Some(func_name) = call
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                {
                    tool_names.entry(call_id).or_insert(func_name);
                }
            }
            if let Some(reasoning) = reasoning {
                block(&mut ids, &header, s.content_thinking, reasoning);
            }
            // An assistant's empty text is left out next to its reasoning or tool calls.
            let skip_empty = assistant && (!tool_calls.is_empty() || reasoning.is_some());
            let mut parts = parts(message, skip_empty).map_err(at)?;
            if open && !tool_calls.is_empty() {
                return Err(at(InvalidRequest::field(
                    "tool_calls",
                    "the last assistant message is left open for the reply to continue, and \
                     a message with tool calls cannot be continued",
                )));
            }
            let media = parts
                .iter()
                .position(|p| matches!(p, Part::Image(_) | Part::Video(_)));
            if let Some(j) = media
                && self.vision.is_some()
                && role != "user"
                && role != "tool"
            {
                return Err(at(InvalidRequest::field(
                    format!("content[{j}]"),
                    format!(
                        "images and video are accepted in user and tool messages, not in a {role} message"
                    ),
                )));
            }
            // An open message is an assistant's, so its parts are text.
            let last = open.then(|| match parts.pop() {
                Some(Part::Text(text)) => text,
                _ => "",
            });
            for (j, part) in parts.into_iter().enumerate() {
                match part {
                    Part::Text(text) => block(&mut ids, &header, s.content_text, text),
                    Part::Image(image) => {
                        ids.extend_from_slice(&header);
                        let position = ids.len();
                        let image_ids = images
                            .image(image, position)
                            .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                        ids.extend(image_ids);
                    }
                    Part::Video(video) => {
                        ids.extend_from_slice(&header);
                        let position = ids.len();
                        let video_ids = images
                            .video(video, position, &|t, out| self.encode_into(t, out))
                            .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                        ids.extend(video_ids);
                    }
                }
            }
            if let Some(last) = last {
                // The last text block stays open: no end marker.
                ids.extend_from_slice(&header);
                ids.push(s.content_text);
                self.encode_into(last, &mut ids);
                continue;
            }
            for (k, call) in tool_calls.iter().enumerate() {
                self.tool_call_block(s, &mut ids, message, k, call)
                    .map_err(at)?;
            }
            if assistant {
                ids.push(s.content_model_end_sampling);
            }
        }
        if !effort_done {
            block(&mut ids, &[s.message_system], s.content_text, &effort_block);
        }
        self.end(s, &mut ids, tools, ending)?;
        Ok(Rendered {
            ids,
            images: images.images,
        })
    }
}

/// Extracts scalar or array `eos_token_id` values from a checkpoint's `config.json` (checking
/// both `text_config.eos_token_id` and top-level `eos_token_id`).
fn extract_config_eos_ids(cfg: &Value) -> Vec<u32> {
    let mut out = Vec::new();
    let mut push_val = |v: &Value| {
        if let Some(n) = v.as_u64().and_then(|x| u32::try_from(x).ok()) {
            if !out.contains(&n) {
                out.push(n);
            }
        } else if let Some(arr) = v.as_array() {
            for item in arr {
                if let Some(n) = item.as_u64().and_then(|x| u32::try_from(x).ok())
                    && !out.contains(&n)
                {
                    out.push(n);
                }
            }
        }
    };
    if let Some(tc) = cfg.get("text_config").and_then(|t| t.get("eos_token_id")) {
        push_val(tc);
    }
    if let Some(top) = cfg.get("eos_token_id") {
        push_val(top);
    }
    out
}
