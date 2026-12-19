//! Chat prompt rendering: OpenAI-style messages to token ids across supported protocols
//! (Inkling 2, ChatML / Qwen 3 & 4, and Llama 3 Instruct).
//!
//! For Inkling checkpoints, rendering follows `chat_template.jinja`, with two adjustments:
//! the `developer` role maps to a system message, and a tool call's `arguments` may be a
//! JSON string as OpenAI clients send them. Text is encoded with special tokens disabled
//! and every marker is pushed as its id, so user text cannot forge structural delimiters.

use std::{
    collections::{HashMap, VecDeque},
    fmt::Write as _,
    hash::{DefaultHasher, Hash as _, Hasher as _},
    path::Path,
    sync::Mutex,
};

use anyhow::Context as _;
use serde_json::{Map, Value};
use siphon::TekkenTokenizer;
use tokenizers::{DecoderWrapper, Tokenizer};

use crate::serve::{
    invalid::{InvalidRequest, one_of},
    vision::{Collector, PromptImage, Vision},
};

/// The roles a chat message may have.
const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

/// Special tokens for ChatML-family models (`<|im_start|>` / `<|im_end|>`, with optional
/// `<think>` and `<tool_call>` tags — covers Qwen 2.5, Qwen 3, Qwen 4, and generic ChatML).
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

/// Special tokens for DeepSeek V2 / V3 / R1 chat models.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeekSpecial {
    pub bos: Option<u32>,
    pub eos: u32,
    pub user: u32,
    pub assistant: u32,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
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

/// Generic fallback special tokens for checkpoints without a recognized chat framing.
#[derive(Clone, Copy, Debug)]
pub struct GenericSpecial {
    pub bos: Option<u32>,
    pub eos: u32,
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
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

/// Flat decoded-byte table for `ByteLevel` decoders: `bytes[offsets[id]..offsets[id + 1]]`
/// holds the exact raw bytes that `tokenizers`'s `ByteLevel::decode_chain` produces for `id`.
struct ByteTable {
    bytes: Vec<u8>,
    offsets: Vec<u32>,
}

impl ByteTable {
    fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let inv = byte_level_inverse();
        let vocab_len = tokenizer.get_vocab_size(true);
        let max_added = tokenizer
            .get_added_tokens_decoder()
            .keys()
            .copied()
            .max()
            .map_or(0, |id| id as usize + 1);
        let len = vocab_len.max(max_added);
        let mut bytes = Vec::with_capacity(len * 6);
        let mut offsets = Vec::with_capacity(len + 1);
        let mut scratch = Vec::with_capacity(64);
        for id in 0..len {
            offsets.push(u32::try_from(bytes.len()).ok()?);
            let Ok(id_u32) = u32::try_from(id) else {
                break;
            };
            if let Some(tok) = tokenizer.id_to_token(id_u32) {
                scratch.clear();
                let mut all_mapped = true;
                for c in tok.chars() {
                    let code = c as usize;
                    if code < inv.len() && inv[code] != u16::MAX {
                        scratch.push(inv[code] as u8);
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if all_mapped {
                    bytes.extend_from_slice(&scratch);
                } else {
                    bytes.extend_from_slice(tok.as_bytes());
                }
            }
        }
        offsets.push(u32::try_from(bytes.len()).ok()?);
        Some(Self { bytes, offsets })
    }

    #[inline]
    fn get(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        let Some(&end) = self.offsets.get(idx + 1) else {
            return &[];
        };
        let start = self.offsets[idx] as usize;
        &self.bytes[start..end as usize]
    }
}

/// Inverse of GPT-2's `bytes_to_unicode` map, matching `tokenizers`'s `ByteLevel` decoder.
fn byte_level_inverse() -> [u16; 512] {
    let mut map = [u16::MAX; 512];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        map[usize::from(b)] = u16::from(b);
    }
    let mut n = 0usize;
    for b in 0..=255u8 {
        if map[usize::from(b)] == u16::MAX {
            map[256 + n] = u16::from(b);
            n += 1;
        }
    }
    map
}

/// Minimum UTF-8 byte length eligible for the per-segment tokenizer cache.
/// Shorter strings (roles, headers, short turns) tokenize in microseconds without locking.
const ENCODE_CACHE_MIN_BYTES: usize = 256;
/// Maximum cached segments in [`EncodeCache`].
const ENCODE_CACHE_MAX_ENTRIES: usize = 32;
/// Maximum combined RAM (UTF-8 key + token ids) held by [`EncodeCache`] (16 MiB).
const ENCODE_CACHE_MAX_BYTES: usize = 16 << 20;

struct EncodeCacheEntry {
    hash: u64,
    text: String,
    ids: Vec<u32>,
}

impl EncodeCacheEntry {
    fn byte_len(&self) -> usize {
        self.text.len() + std::mem::size_of_val(self.ids.as_slice())
    }
}

/// Bounded exact-match LRU cache for large repeated text segments (system prompts, tool
/// schemas, multi-turn histories, and long-context warm next-turn prompts).
#[derive(Default)]
struct EncodeCache {
    entries: VecDeque<EncodeCacheEntry>,
    bytes: usize,
}

impl EncodeCache {
    fn hash_text(text: &str) -> u64 {
        let mut h = DefaultHasher::new();
        text.hash(&mut h);
        h.finish()
    }

    fn get_into(&mut self, hash: u64, text: &str, out: &mut Vec<u32>) -> bool {
        let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.text.len() == text.len() && e.text == text)
        else {
            return false;
        };
        if let Some(entry) = self.entries.remove(idx) {
            out.extend_from_slice(&entry.ids);
            self.entries.push_front(entry);
            return true;
        }
        false
    }

    fn insert(&mut self, hash: u64, text: &str, ids: &[u32]) {
        let entry_bytes = text.len() + std::mem::size_of_val(ids);
        if entry_bytes > ENCODE_CACHE_MAX_BYTES {
            return;
        }
        if let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.text.len() == text.len() && e.text == text)
            && let Some(old) = self.entries.remove(idx)
        {
            self.bytes = self.bytes.saturating_sub(old.byte_len());
        }
        while (self.entries.len() >= ENCODE_CACHE_MAX_ENTRIES
            || self.bytes.saturating_add(entry_bytes) > ENCODE_CACHE_MAX_BYTES)
            && let Some(evicted) = self.entries.pop_back()
        {
            self.bytes = self.bytes.saturating_sub(evicted.byte_len());
        }
        let entry = EncodeCacheEntry {
            hash,
            text: text.to_owned(),
            ids: ids.to_vec(),
        };
        self.bytes = self.bytes.saturating_add(entry.byte_len());
        self.entries.push_front(entry);
    }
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
        let mut vocab = Self::from_tokenizer(tokenizer)?;
        if let ChatProtocol::ChatMl(ref mut c) = vocab.protocol
            && (dir.join("encoding_qwen4.py").exists()
                || dir.join("qwen4_detector.py").exists()
                || std::fs::read_to_string(dir.join("config.json"))
                    .is_ok_and(|cfg| cfg.contains("\"qwen4")))
        {
            c.xml_tool_calls = true;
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
            ChatProtocol::ChatMl(ChatMlSpecial {
                endoftext: opt_id(&["<|endoftext|>", "<|end_of_text|>"]),
                im_start: id(&["<|im_start|>"])?,
                im_end: id(&["<|im_end|>"])?,
                think_start: opt_id(&["<think>"]),
                think_end: opt_id(&["</think>"]),
                tool_call_start: opt_id(&["<tool_call>"]),
                tool_call_end: opt_id(&["</tool_call>"]),
                xml_tool_calls: tokenizer.token_to_id("<tts_pad>").is_some(),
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
            })
        } else if let Some(eos) = opt_id(&[
            "</s>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<eos>",
            "<|eos_token|>",
        ]) {
            ChatProtocol::Generic(GenericSpecial {
                bos: opt_id(&["<s>", "<bos>", "<|begin_of_text|>"]),
                eos,
                think_start: opt_id(&["<think>"]),
                think_end: opt_id(&["</think>"]),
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
        match self.protocol {
            ChatProtocol::Inkling(s) => vec![s.content_model_end_sampling, s.endoftext],
            ChatProtocol::ChatMl(c) => {
                let mut out = vec![c.im_end];
                if let Some(eot) = c.endoftext
                    && eot != c.im_end
                {
                    out.push(eot);
                }
                out
            }
            ChatProtocol::Llama3(l) => {
                let mut out = vec![l.eot_id];
                if let Some(eot) = l.end_of_text
                    && eot != l.eot_id
                {
                    out.push(eot);
                }
                out
            }
            ChatProtocol::Gemma(g) => {
                let mut out = vec![g.end_of_turn];
                if let Some(eos) = g.eos
                    && eos != g.end_of_turn
                {
                    out.push(eos);
                }
                out
            }
            ChatProtocol::DeepSeek(d) => vec![d.eos],
            ChatProtocol::Mistral5(m) => vec![m.eos],
            ChatProtocol::MuseGlimmer(m) => {
                let mut out = vec![m.eot];
                if let Some(eot) = m.end_of_text
                    && eot != m.eot
                {
                    out.push(eot);
                }
                out
            }
            ChatProtocol::Generic(g) => vec![g.eos],
        }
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

impl Vocab {
    /// Appends one Inkling block: `header`, the content kind `kind`, `text` and the end marker.
    fn block(&self, s: Special, ids: &mut Vec<u32>, header: &[u32], kind: u32, text: &str) {
        ids.extend_from_slice(header);
        ids.push(kind);
        self.encode_into(text, ids);
        ids.push(s.end_message);
    }

    /// Appends the system block that declares `tools`.
    fn declare_tools(
        &self,
        s: Special,
        ids: &mut Vec<u32>,
        tools: &[Value],
    ) -> Result<(), InvalidRequest> {
        let specs: Vec<Value> = tools
            .iter()
            .enumerate()
            .map(|(k, tool)| tool_spec(tool).map_err(|e| e.within(format_args!("tools[{k}]"))))
            .collect::<Result<_, _>>()?;
        let mut header = vec![s.message_system];
        self.encode_into("tool_declare", &mut header);
        let specs = canonical_json(&Value::Array(specs));
        self.block(s, ids, &header, s.content_xml, &specs);
        Ok(())
    }

    /// Appends what `ending` adds after the messages.
    fn end(
        &self,
        s: Special,
        ids: &mut Vec<u32>,
        tools: &[Value],
        ending: &Ending<'_>,
    ) -> Result<(), InvalidRequest> {
        match *ending {
            Ending::Generate => ids.push(s.message_model),
            Ending::Answer => {
                self.block(s, ids, &[s.message_model], s.content_thinking, OFF_THOUGHT);
                ids.push(s.message_model);
            }
            Ending::Bare | Ending::Continue => {}
            Ending::Call(name) => {
                if !tools
                    .iter()
                    .any(|tool| tool_function_name(tool) == Some(name))
                {
                    let names: Vec<&str> = tools.iter().filter_map(tool_function_name).collect();
                    let declared = if names.is_empty() {
                        "the request declares no tools".to_owned()
                    } else {
                        format!("the request's tools are {}", one_of(&names))
                    };
                    return Err(InvalidRequest::field(
                        "tool_choice",
                        format!(
                            "names the tool {}, which is not declared; {declared}",
                            crate::serve::invalid::quote(name)
                        ),
                    ));
                }
                ids.push(s.message_model);
                self.encode_into(name, ids);
                ids.push(s.content_invoke_tool_json);
            }
            Ending::AnyCall => {
                if tools.is_empty() {
                    return Err(InvalidRequest::field(
                        "tool_choice",
                        "requires a tool call, but the request declares no tools",
                    ));
                }
                ids.extend([s.message_model, s.content_invoke_tool_json]);
            }
        }
        Ok(())
    }

    /// Appends the block of tool call `k` that the assistant `message` made.
    fn tool_call_block(
        &self,
        s: Special,
        ids: &mut Vec<u32>,
        message: &Value,
        k: usize,
        call: &Value,
    ) -> Result<(), InvalidRequest> {
        let (name, args) =
            tool_call(call).map_err(|e| e.within(format_args!("tool_calls[{k}]")))?;
        if let Some(own) = non_empty(message, "name")
            && own != name
        {
            return Err(InvalidRequest::field(
                "name",
                format!(
                    "{} does not match the function name {} of tool_calls[{k}]",
                    crate::serve::invalid::quote(own),
                    crate::serve::invalid::quote(name)
                ),
            ));
        }
        let mut header = vec![s.message_model];
        self.encode_into(name, &mut header);
        let mut payload = Vec::with_capacity(64);
        payload.extend_from_slice(br#"{"name":"#);
        let _ = serde_json::to_writer(&mut payload, name);
        payload.extend_from_slice(br#","args":"#);
        write_canonical_map(&args, &mut payload);
        payload.push(b'}');
        let payload = String::from_utf8(payload).expect("serde_json emits valid UTF-8");
        self.block(s, ids, &header, s.content_invoke_tool_json, &payload);
        Ok(())
    }

    /// Renders OpenAI chat messages using the ChatML `<|im_start|>` / `<|im_end|>` protocol
    /// (with optional `<think>` reasoning and `<tool_call>` framing for Qwen 3 / Qwen 4).
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors the ChatML / Qwen chat template in one linear pass"
    )]
    fn render_chatml(
        &self,
        q: ChatMlSpecial,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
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

        let has_thinking = q.think_start.is_some() && q.think_end.is_some();
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        let mut images = Collector::new(self.vision.as_ref());
        let effort_label = if matches!(ending, Ending::Answer) || effort <= 0.0 {
            "off"
        } else if effort <= 0.35 {
            "low"
        } else if effort <= 0.95 {
            "high"
        } else {
            "xhigh"
        };

        // Emit leading system turn for reasoning effort (thinking models) and/or tools.
        if has_thinking || !tools.is_empty() {
            ids.push(q.im_start);
            self.encode_into("system\n", &mut ids);
            if has_thinking {
                self.encode_into(
                    &format!("Reasoning effort is set to {effort_label}."),
                    &mut ids,
                );
            }
            if !tools.is_empty() {
                let prefix = if has_thinking { "\n\n" } else { "" };
                let mut tool_text = format!(
                    "{prefix}# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                     You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                );
                for t in tools {
                    tool_text.push_str(&t.to_string());
                    tool_text.push('\n');
                }
                if q.xml_tool_calls {
                    tool_text.push_str(
                        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                    );
                    self.encode_into(&tool_text, &mut ids);
                    if let Some(tc_start) = q.tool_call_start {
                        ids.push(tc_start);
                    } else {
                        self.encode_into("<tool_call>", &mut ids);
                    }
                    self.encode_into(
                        "\n<function={function-name}>\n\
                         <parameter={parameter-name}>\n\
                         {parameter-value}\n\
                         </parameter>\n\
                         </function>\n",
                        &mut ids,
                    );
                    if let Some(tc_end) = q.tool_call_end {
                        ids.push(tc_end);
                    } else {
                        self.encode_into("</tool_call>", &mut ids);
                    }
                } else {
                    tool_text.push_str(
                        "</tools>\n\nFor each function call, return a json object with function name and \
                         arguments within <tool_call></tool_call> XML tags:\n",
                    );
                    self.encode_into(&tool_text, &mut ids);
                    if let Some(tc_start) = q.tool_call_start {
                        ids.push(tc_start);
                    } else {
                        self.encode_into("<tool_call>", &mut ids);
                    }
                    self.encode_into(
                        "\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n",
                        &mut ids,
                    );
                    if let Some(tc_end) = q.tool_call_end {
                        ids.push(tc_end);
                    } else {
                        self.encode_into("</tool_call>", &mut ids);
                    }
                }
            }
            ids.push(q.im_end);
            self.encode_into("\n", &mut ids);
        }

        for (i, message) in messages.iter().enumerate() {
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

            match role {
                "system" | "developer" => {
                    let text = extract_text_content(message).map_err(at)?;
                    ids.push(q.im_start);
                    self.encode_into("system\n", &mut ids);
                    self.encode_into(&text, &mut ids);
                    ids.push(q.im_end);
                    self.encode_into("\n", &mut ids);
                }
                "user" => {
                    let msg_parts = parts(message, false).map_err(at)?;
                    ids.push(q.im_start);
                    self.encode_into("user\n", &mut ids);
                    for (j, part) in msg_parts.into_iter().enumerate() {
                        match part {
                            Part::Text(text) => self.encode_into(text, &mut ids),
                            Part::Image(img) => {
                                let pos = ids.len();
                                let img_ids = images
                                    .image(img, pos)
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&img_ids);
                            }
                            Part::Video(vid) => {
                                let pos = ids.len();
                                let vid_ids = images
                                    .video(vid, pos, &|t, out| self.encode_into(t, out))
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&vid_ids);
                            }
                        }
                    }
                    ids.push(q.im_end);
                    self.encode_into("\n", &mut ids);
                }
                "tool" => {
                    let msg_parts = parts(message, false).map_err(at)?;
                    ids.push(q.im_start);
                    self.encode_into("tool\n", &mut ids);
                    for (j, part) in msg_parts.into_iter().enumerate() {
                        match part {
                            Part::Text(text) => self.encode_into(text, &mut ids),
                            Part::Image(img) => {
                                let pos = ids.len();
                                let img_ids = images
                                    .image(img, pos)
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&img_ids);
                            }
                            Part::Video(vid) => {
                                let pos = ids.len();
                                let vid_ids = images
                                    .video(vid, pos, &|t, out| self.encode_into(t, out))
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&vid_ids);
                            }
                        }
                    }
                    self.encode_into("\n", &mut ids);
                    ids.push(q.im_end);
                    self.encode_into("\n", &mut ids);
                }
                "assistant" => {
                    let text = extract_text_content(message).map_err(at)?;
                    ids.push(q.im_start);
                    self.encode_into("assistant\n", &mut ids);
                    if let (Some(ts), Some(te)) = (q.think_start, q.think_end) {
                        ids.push(ts);
                        if let Some(rc) = message
                            .get("reasoning_content")
                            .or_else(|| message.get("reasoning"))
                            .and_then(Value::as_str)
                        {
                            let trimmed = rc.trim();
                            if !trimmed.is_empty() {
                                self.encode_into(trimmed, &mut ids);
                            }
                        }
                        ids.push(te);
                    }
                    let rendered_text = if open { text.as_str() } else { text.trim() };
                    self.encode_into(rendered_text, &mut ids);
                    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                        for (k, call) in calls.iter().enumerate() {
                            let (name, args) = tool_call(call)
                                .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                            if q.xml_tool_calls {
                                if let Some(tc_start) = q.tool_call_start {
                                    ids.push(tc_start);
                                } else {
                                    self.encode_into("<tool_call>", &mut ids);
                                }
                                self.encode_into("\n", &mut ids);
                                let body = format_xml_tool_call(name, &args);
                                self.encode_into(&body, &mut ids);
                                if let Some(tc_end) = q.tool_call_end {
                                    ids.push(tc_end);
                                } else {
                                    self.encode_into("</tool_call>", &mut ids);
                                }
                            } else {
                                self.encode_into("\n", &mut ids);
                                if let Some(tc_start) = q.tool_call_start {
                                    ids.push(tc_start);
                                } else {
                                    self.encode_into("<tool_call>", &mut ids);
                                }
                                self.encode_into("\n", &mut ids);
                                let mut payload = Vec::with_capacity(64);
                                payload.extend_from_slice(br#"{"name":"#);
                                let _ = serde_json::to_writer(&mut payload, name);
                                payload.extend_from_slice(br#","arguments":"#);
                                write_canonical_map(&args, &mut payload);
                                payload.push(b'}');
                                let payload = String::from_utf8(payload)
                                    .expect("serde_json emits valid UTF-8");
                                self.encode_into(&payload, &mut ids);
                                self.encode_into("\n", &mut ids);
                                if let Some(tc_end) = q.tool_call_end {
                                    ids.push(tc_end);
                                } else {
                                    self.encode_into("</tool_call>", &mut ids);
                                }
                            }
                        }
                    }
                    if !open {
                        ids.push(q.im_end);
                        self.encode_into("\n", &mut ids);
                    }
                }
                _ => return Err(bad_role()),
            }
        }

        match ending {
            Ending::Generate => {
                ids.push(q.im_start);
                self.encode_into("assistant\n", &mut ids);
                if let Some(ts) = q.think_start {
                    ids.push(ts);
                }
            }
            Ending::Answer => {
                ids.push(q.im_start);
                self.encode_into("assistant\n", &mut ids);
                if let (Some(ts), Some(te)) = (q.think_start, q.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
            }
            Ending::Bare | Ending::Continue => {}
            Ending::Call(name) => {
                ids.push(q.im_start);
                self.encode_into("assistant\n", &mut ids);
                if let (Some(ts), Some(te)) = (q.think_start, q.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
                if let Some(tc_start) = q.tool_call_start {
                    ids.push(tc_start);
                } else {
                    self.encode_into("<tool_call>", &mut ids);
                }
                if q.xml_tool_calls {
                    self.encode_into(&format!("\n<function={name}>\n"), &mut ids);
                } else {
                    self.encode_into("\n{\"name\":", &mut ids);
                    let quoted = serde_json::to_string(name).expect("string JSON encodes");
                    self.encode_into(&quoted, &mut ids);
                    self.encode_into(",\"arguments\":", &mut ids);
                }
            }
            Ending::AnyCall => {
                ids.push(q.im_start);
                self.encode_into("assistant\n", &mut ids);
                if let (Some(ts), Some(te)) = (q.think_start, q.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
                if let Some(tc_start) = q.tool_call_start {
                    ids.push(tc_start);
                } else {
                    self.encode_into("<tool_call>", &mut ids);
                }
                self.encode_into("\n", &mut ids);
            }
        }
        Ok(Rendered {
            ids,
            images: images.images,
        })
    }

    /// Renders OpenAI chat messages using the Llama 3 Instruct header/EOT protocol.
    fn render_llama3(
        &self,
        l: Llama3Special,
        messages: &[Value],
        tools: &[Value],
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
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
        ids.push(l.begin_of_text);

        if !tools.is_empty() {
            ids.push(l.start_header_id);
            self.encode_into("system", &mut ids);
            ids.push(l.end_header_id);
            self.encode_into("\n\nAvailable functions:\n", &mut ids);
            for t in tools {
                self.encode_into(&t.to_string(), &mut ids);
                self.encode_into("\n", &mut ids);
            }
            ids.push(l.eot_id);
        }

        for (i, message) in messages.iter().enumerate() {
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
            let header_role = match role {
                "system" | "developer" => "system",
                "user" => "user",
                "assistant" => "assistant",
                "tool" => "ipython",
                _ => return Err(bad_role()),
            };
            let text = extract_text_content(message).map_err(at)?;

            ids.push(l.start_header_id);
            self.encode_into(header_role, &mut ids);
            ids.push(l.end_header_id);
            self.encode_into("\n\n", &mut ids);
            self.encode_into(&text, &mut ids);
            if !open {
                ids.push(l.eot_id);
            }
        }

        match ending {
            Ending::Generate | Ending::Answer | Ending::AnyCall => {
                ids.push(l.start_header_id);
                self.encode_into("assistant", &mut ids);
                ids.push(l.end_header_id);
                self.encode_into("\n\n", &mut ids);
            }
            Ending::Call(name) => {
                ids.push(l.start_header_id);
                self.encode_into("assistant", &mut ids);
                ids.push(l.end_header_id);
                self.encode_into("\n\n{\"name\":", &mut ids);
                let quoted = serde_json::to_string(name).expect("string JSON encodes");
                self.encode_into(&quoted, &mut ids);
                self.encode_into(",\"arguments\":", &mut ids);
            }
            Ending::Bare | Ending::Continue => {}
        }

        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }

    /// Renders OpenAI chat messages using the Gemma `<start_of_turn>` / `<end_of_turn>` protocol.
    fn render_gemma(
        &self,
        g: GemmaSpecial,
        messages: &[Value],
        tools: &[Value],
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        let continuing = matches!(ending, Ending::Continue);
        check_continue_last_assistant(continuing, messages)?;
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        if let Some(bos) = g.bos {
            ids.push(bos);
        }
        let mut system_prefix = String::new();
        if !tools.is_empty() {
            system_prefix.push_str("Available functions:\n");
            for t in tools {
                system_prefix.push_str(&t.to_string());
                system_prefix.push('\n');
            }
            system_prefix.push('\n');
        }
        for (i, message) in messages.iter().enumerate() {
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            let text = extract_text_content(message).map_err(at)?;
            match role {
                "system" | "developer" => {
                    system_prefix.push_str(&text);
                    system_prefix.push_str("\n\n");
                }
                "user" | "tool" => {
                    ids.push(g.start_of_turn);
                    self.encode_into("user\n", &mut ids);
                    if !system_prefix.is_empty() {
                        self.encode_into(&system_prefix, &mut ids);
                        system_prefix.clear();
                    }
                    self.encode_into(&text, &mut ids);
                    ids.push(g.end_of_turn);
                    self.encode_into("\n", &mut ids);
                }
                "assistant" => {
                    ids.push(g.start_of_turn);
                    self.encode_into("model\n", &mut ids);
                    self.encode_into(&text, &mut ids);
                    if !open {
                        ids.push(g.end_of_turn);
                        self.encode_into("\n", &mut ids);
                    }
                }
                _ => unreachable!("validated by message_role"),
            }
        }
        if !system_prefix.is_empty() {
            ids.push(g.start_of_turn);
            self.encode_into("user\n", &mut ids);
            self.encode_into(&system_prefix, &mut ids);
            ids.push(g.end_of_turn);
            self.encode_into("\n", &mut ids);
        }
        match ending {
            Ending::Generate | Ending::Answer | Ending::AnyCall => {
                ids.push(g.start_of_turn);
                self.encode_into("model\n", &mut ids);
            }
            Ending::Call(name) => {
                ids.push(g.start_of_turn);
                self.encode_into("model\n{\"name\":", &mut ids);
                let quoted = serde_json::to_string(name).expect("string JSON encodes");
                self.encode_into(&quoted, &mut ids);
                self.encode_into(",\"arguments\":", &mut ids);
            }
            Ending::Bare | Ending::Continue => {}
        }
        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }

    /// Renders OpenAI chat messages using the DeepSeek `<｜User｜>` / `<｜Assistant｜>` protocol.
    fn render_deepseek(
        &self,
        d: DeepSeekSpecial,
        messages: &[Value],
        tools: &[Value],
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        let continuing = matches!(ending, Ending::Continue);
        check_continue_last_assistant(continuing, messages)?;
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        if let Some(bos) = d.bos {
            ids.push(bos);
        }
        if !tools.is_empty() {
            self.encode_into("Available functions:\n", &mut ids);
            for t in tools {
                self.encode_into(&t.to_string(), &mut ids);
                self.encode_into("\n", &mut ids);
            }
            self.encode_into("\n", &mut ids);
        }
        for (i, message) in messages.iter().enumerate() {
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            let text = extract_text_content(message).map_err(at)?;
            match role {
                "system" | "developer" => {
                    self.encode_into(&text, &mut ids);
                    self.encode_into("\n", &mut ids);
                }
                "user" | "tool" => {
                    ids.push(d.user);
                    self.encode_into(&text, &mut ids);
                }
                "assistant" => {
                    ids.push(d.assistant);
                    self.encode_into(&text, &mut ids);
                    if !open {
                        ids.push(d.eos);
                    }
                }
                _ => unreachable!("validated by message_role"),
            }
        }
        match ending {
            Ending::Generate => {
                ids.push(d.assistant);
                if let Some(ts) = d.think_start {
                    ids.push(ts);
                }
            }
            Ending::Answer | Ending::AnyCall => {
                ids.push(d.assistant);
                if let (Some(ts), Some(te)) = (d.think_start, d.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
            }
            Ending::Call(name) => {
                ids.push(d.assistant);
                self.encode_into("{\"name\":", &mut ids);
                let quoted = serde_json::to_string(name).expect("string JSON encodes");
                self.encode_into(&quoted, &mut ids);
                self.encode_into(",\"arguments\":", &mut ids);
            }
            Ending::Bare | Ending::Continue => {}
        }
        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }

    /// Renders OpenAI chat messages using Mistral 5 Tekken v15 (`InstructTokenizerV15`) framing:
    /// `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS][INST]...[/INST]`,
    /// native `[TOOL_CALLS]name[ARGS]{...}` assistant tool calls, and `[TOOL_RESULTS]...[/TOOL_RESULTS]` tool responses.
    #[expect(
        clippy::too_many_lines,
        reason = "renders Mistral 5 Tekken v15 system, tools, settings, user, assistant, and tool turns"
    )]
    fn render_mistral5(
        &self,
        m: Mistral5Special,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        let continuing = matches!(ending, Ending::Continue);
        check_continue_last_assistant(continuing, messages)?;
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        ids.push(m.bos);

        let mut system_text = String::new();
        for (i, message) in messages.iter().enumerate() {
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            if matches!(role, "system" | "developer") {
                let text = extract_text_content(message).map_err(at)?;
                if !text.is_empty() {
                    if !system_text.is_empty() {
                        system_text.push_str("\n\n");
                    }
                    system_text.push_str(&text);
                }
            }
        }
        if !system_text.is_empty() {
            ids.push(m.system_start);
            self.encode_into(&system_text, &mut ids);
            ids.push(m.system_end);
        }

        let encode_tools_and_settings = |ids: &mut Vec<u32>| {
            if !tools.is_empty() {
                let cleaned: Vec<Value> = tools
                    .iter()
                    .map(|t| {
                        let mut v = t.clone();
                        if let Some(func) = v.get_mut("function").and_then(Value::as_object_mut) {
                            func.remove("strict");
                        }
                        v
                    })
                    .collect();
                let json_str = serde_json::to_string(&cleaned).unwrap_or_else(|_| "[]".to_owned());
                ids.push(m.available_tools_start);
                self.encode_into(&json_str, ids);
                ids.push(m.available_tools_end);
            }
            if !matches!(ending, Ending::Answer) && effort > 0.0 {
                let level = if effort <= 0.35 {
                    "low"
                } else if effort <= 0.95 {
                    "high"
                } else {
                    "max"
                };
                ids.push(m.model_settings_start);
                self.encode_into(&format!(r#"{{"reasoning_effort": "{level}"}}"#), ids);
                ids.push(m.model_settings_end);
            }
        };

        let mut emitted_tools_settings = false;
        for (i, message) in messages.iter().enumerate() {
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            let text = extract_text_content(message).map_err(at)?;
            match role {
                "system" | "developer" => {}
                "user" => {
                    if !emitted_tools_settings {
                        encode_tools_and_settings(&mut ids);
                        emitted_tools_settings = true;
                    }
                    ids.push(m.inst_start);
                    self.encode_into(&text, &mut ids);
                    ids.push(m.inst_end);
                }
                "tool" => {
                    ids.push(m.tool_results_start);
                    self.encode_into(&text, &mut ids);
                    ids.push(m.tool_results_end);
                }
                "assistant" => {
                    if let Some(rc) = message
                        .get("reasoning_content")
                        .or_else(|| message.get("reasoning"))
                        .and_then(Value::as_str)
                        && !rc.is_empty()
                    {
                        ids.push(m.think_start);
                        self.encode_into(rc, &mut ids);
                        ids.push(m.think_end);
                    }
                    if !text.is_empty() {
                        self.encode_into(&text, &mut ids);
                    }
                    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                        for (k, call) in calls.iter().enumerate() {
                            let (name, args) = tool_call(call)
                                .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                            ids.push(m.tool_calls);
                            self.encode_into(name, &mut ids);
                            ids.push(m.args);
                            let mut payload = Vec::with_capacity(64);
                            write_canonical_map(&args, &mut payload);
                            let payload =
                                String::from_utf8(payload).expect("serde_json emits valid UTF-8");
                            self.encode_into(&payload, &mut ids);
                        }
                    }
                    if !open {
                        ids.push(m.eos);
                    }
                }
                _ => unreachable!("validated by message_role"),
            }
        }
        if !emitted_tools_settings {
            encode_tools_and_settings(&mut ids);
        }

        match ending {
            Ending::Answer => {
                ids.push(m.think_start);
                ids.push(m.think_end);
            }
            Ending::Call(name) => {
                ids.push(m.tool_calls);
                self.encode_into(name, &mut ids);
                ids.push(m.args);
            }
            Ending::AnyCall => {
                ids.push(m.tool_calls);
            }
            Ending::Generate | Ending::Bare | Ending::Continue => {}
        }

        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }

    /// Renders a chat prompt for Meta Muse Glimmer 1.5 matching `chat_template.jinja`.
    #[expect(
        clippy::too_many_lines,
        reason = "renders Muse Glimmer 1.5 system, ATEM tools, reasoning strength, recipients, and turns"
    )]
    fn render_muse_glimmer(
        &self,
        m: MuseGlimmerSpecial,
        messages: &[Value],
        tools: &[Value],
        effort: f64,
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        let continuing = matches!(ending, Ending::Continue);
        check_continue_last_assistant(continuing, messages)?;
        let esc = |s: &str| {
            s.replace("<|", "< |")
                .replace("<image>", "< image>")
                .replace("<video>", "< video>")
        };
        let esc_header = |s: &str| esc(s).replace(['\r', '\n'], " ");
        let esc_attr = |s: &str| {
            esc_header(s)
                .replace('&', "&amp;")
                .replace('"', "&quot;")
                .replace('\'', "&#39;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
        };

        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(128));
        let mut images = Collector::new(self.vision.as_ref());
        ids.push(m.begin_of_text);

        let mut first_system = None;
        let mut rest_start = 0usize;
        if let Some(first) = messages.first() {
            let role = message_role(first).map_err(|e| e.within("messages[0]"))?;
            if matches!(role, "system" | "developer") {
                let raw = extract_text_content(first).map_err(|e| e.within("messages[0]"))?;
                let normalized = esc(&raw)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH");
                if !normalized.is_empty() {
                    first_system = Some(normalized);
                }
                rest_start = 1;
            }
        }

        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .to_owned(),
            "Knowledge cutoff: 2026-02-28.".to_owned(),
        ];
        if let Some(inst) = &first_system {
            sys_parts.push(inst.clone());
        }
        if !tools.is_empty() {
            let mut block = String::from(
                "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
                 You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
                 <atem:function_calls>\n\
                 <atem:invoke name=\"$FUNCTION_NAME\">\n\
                 <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
                 ...\n\
                 </atem:invoke>\n\
                 </atem:function_calls>\n\n\
                 String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
                 Here are the functions available in JSONSchema format:\n\
                 // Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas",
            );
            for tool in tools {
                let func = tool.get("function").unwrap_or(tool);
                let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                let desc = func
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let mut params = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new()));
                if let Value::Object(ref mut obj) = params {
                    if obj.is_empty() {
                        obj.insert("type".to_owned(), Value::String("object".to_owned()));
                        obj.insert("properties".to_owned(), Value::Object(Map::new()));
                        obj.insert("additionalProperties".to_owned(), Value::Bool(false));
                    } else if !obj.contains_key("additionalProperties") {
                        obj.insert("additionalProperties".to_owned(), Value::Bool(false));
                    }
                }
                let name_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_owned());
                let desc_json = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".to_owned());
                let params_json =
                    serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_owned());
                let _ = write!(
                    block,
                    "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                    esc(&name_json),
                    esc(&desc_json),
                    esc(&params_json),
                );
            }
            block.push_str(
                "\n\nTool Use Constraints:\n\
                 You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
            );
            sys_parts.push(block);
        }

        let has_custom_strength = first_system
            .as_deref()
            .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
        if !has_custom_strength && !matches!(ending, Ending::Answer) {
            let strength = if effort <= 0.35 {
                8u32
            } else if effort <= 0.75 {
                32u32
            } else if effort <= 0.95 {
                256u32
            } else {
                512u32
            };
            sys_parts.push(format!("Reasoning strength: {strength}."));
        }

        let mut recipients = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
        let mut valid_block = String::from(
            "Use the appropriate recipient for each message:\n\n\
             - \"self\": private reasoning and tool planning.\n\
             - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
        );
        if let Some(first_tool) = tools.first() {
            let fname = first_tool
                .get("function")
                .unwrap_or(first_tool)
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool");
            recipients.push(format!("\"[func_name] (e.g., {})\"", esc_header(fname)));
            valid_block.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
        recipients.push("\"user\"".to_owned());
        valid_block.push_str(
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ",
        );
        valid_block.push_str(&recipients.join(", "));
        valid_block.push('.');
        sys_parts.push(valid_block);

        ids.push(m.start);
        self.encode_into("system", &mut ids);
        ids.push(m.message);
        self.encode_into(&sys_parts.join("\n\n"), &mut ids);
        ids.push(m.eot);

        // Map tool_call_id -> tool name for tool role turns lacking `name`.
        let mut tc_names: HashMap<String, String> = HashMap::new();
        for msg in messages {
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    if let (Some(id_s), Ok((name, _))) =
                        (call.get("id").and_then(Value::as_str), tool_call(call))
                    {
                        tc_names.insert(id_s.to_owned(), name.to_owned());
                    }
                }
            }
        }

        let rest = &messages[rest_start..];
        for (idx, message) in rest.iter().enumerate() {
            let i = idx + rest_start;
            let open = continuing && idx + 1 == rest.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            let next_same_role = rest
                .get(idx + 1)
                .and_then(|n| n.get("role"))
                .and_then(Value::as_str)
                == Some(role);
            let end_tok = if next_same_role { m.eom } else { m.eot };
            match role {
                "system" | "developer" => {
                    let text = extract_text_content(message).map_err(at)?;
                    ids.push(m.start);
                    self.encode_into(role, &mut ids);
                    ids.push(m.message);
                    self.encode_into(&esc(&text), &mut ids);
                    ids.push(m.eot);
                }
                "user" => {
                    let msg_parts = parts(message, false).map_err(at)?;
                    ids.push(m.start);
                    self.encode_into("user", &mut ids);
                    ids.push(m.message);
                    for (j, part) in msg_parts.into_iter().enumerate() {
                        match part {
                            Part::Text(t) => self.encode_into(&esc(t), &mut ids),
                            Part::Image(img) => {
                                let pos = ids.len();
                                let img_ids = images
                                    .image(img, pos)
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&img_ids);
                            }
                            Part::Video(vid) => {
                                let pos = ids.len();
                                let vid_ids = images
                                    .video(vid, pos, &|t, out| self.encode_into(t, out))
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&vid_ids);
                            }
                        }
                    }
                    ids.push(m.eot);
                }
                "tool" => {
                    let msg_parts = parts(message, false).map_err(at)?;
                    let tname = message
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| {
                            message
                                .get("tool_call_id")
                                .and_then(Value::as_str)
                                .and_then(|cid| tc_names.get(cid).cloned())
                        })
                        .unwrap_or_else(|| "tool".to_owned());
                    ids.push(m.start);
                    self.encode_into(&format!("tool {}", esc_header(&tname)), &mut ids);
                    ids.push(m.message);
                    self.encode_into(
                        &format!("<tool_output name=\"{}\">\n", esc_attr(&tname)),
                        &mut ids,
                    );
                    for (j, part) in msg_parts.into_iter().enumerate() {
                        match part {
                            Part::Text(t) => self.encode_into(&esc(t), &mut ids),
                            Part::Image(img) => {
                                let pos = ids.len();
                                let img_ids = images
                                    .image(img, pos)
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&img_ids);
                            }
                            Part::Video(vid) => {
                                let pos = ids.len();
                                let vid_ids = images
                                    .video(vid, pos, &|t, out| self.encode_into(t, out))
                                    .map_err(|e| at(e.within(format_args!("content[{j}]"))))?;
                                ids.extend_from_slice(&vid_ids);
                            }
                        }
                    }
                    self.encode_into("\n</tool_output>", &mut ids);
                    ids.push(m.eot);
                }
                "assistant" => {
                    let text = extract_text_content(message).map_err(at)?;
                    if let Some(rc) = message
                        .get("reasoning_content")
                        .or_else(|| message.get("reasoning"))
                        .and_then(Value::as_str)
                        && !rc.is_empty()
                    {
                        ids.push(m.start);
                        self.encode_into("assistant to=self", &mut ids);
                        ids.push(m.message);
                        self.encode_into(&esc(rc), &mut ids);
                        ids.push(m.eom);
                    }
                    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array)
                        && !calls.is_empty()
                    {
                        if !text.is_empty() {
                            ids.push(m.start);
                            self.encode_into("assistant to=commentary", &mut ids);
                            ids.push(m.message);
                            self.encode_into(&esc(&text), &mut ids);
                            ids.push(m.eom);
                        }
                        for (k, call) in calls.iter().enumerate() {
                            let (name, args) = tool_call(call)
                                .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                            ids.push(m.start);
                            self.encode_into(
                                &format!("assistant to={}", esc_header(name)),
                                &mut ids,
                            );
                            ids.push(m.message);
                            let mut atem = format!(
                                "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                                esc_attr(name)
                            );
                            for (pk, pv) in &args {
                                let _ = write!(atem, "<atem:parameter name=\"{}\">", esc_attr(pk));
                                match pv {
                                    Value::Bool(b) => {
                                        atem.push_str(if *b { "true" } else { "false" });
                                    }
                                    Value::Null => atem.push_str("null"),
                                    Value::String(s) => atem.push_str(&esc(s)),
                                    Value::Number(n) => {
                                        let _ = write!(atem, "{n}");
                                    }
                                    Value::Array(_) | Value::Object(_) => {
                                        let s = serde_json::to_string(pv)
                                            .unwrap_or_else(|_| "{}".to_owned());
                                        atem.push_str(&esc(&s));
                                    }
                                }
                                atem.push_str("</atem:parameter>\n");
                            }
                            atem.push_str("</atem:invoke>\n</atem:function_calls>");
                            self.encode_into(&atem, &mut ids);
                            if !(open && k + 1 == calls.len()) {
                                ids.push(if k + 1 == calls.len() { end_tok } else { m.eom });
                            }
                        }
                    } else {
                        ids.push(m.start);
                        self.encode_into("assistant to=user", &mut ids);
                        ids.push(m.message);
                        if !text.is_empty() {
                            self.encode_into(&esc(&text), &mut ids);
                        }
                        if !open {
                            ids.push(m.eot);
                        }
                    }
                }
                _ => unreachable!("validated by message_role"),
            }
        }

        match ending {
            Ending::Generate => {
                ids.push(m.start);
                self.encode_into("assistant", &mut ids);
            }
            Ending::Answer => {
                ids.push(m.start);
                self.encode_into("assistant to=user", &mut ids);
                ids.push(m.message);
            }
            Ending::Call(name) => {
                ids.push(m.start);
                self.encode_into(&format!("assistant to={}", esc_header(name)), &mut ids);
                ids.push(m.message);
                self.encode_into(
                    &format!(
                        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                        esc_attr(name)
                    ),
                    &mut ids,
                );
            }
            Ending::AnyCall => {
                ids.push(m.start);
                self.encode_into("assistant to=", &mut ids);
            }
            Ending::Bare | Ending::Continue => {}
        }

        Ok(Rendered {
            ids,
            images: images.images,
        })
    }

    /// Fallback chat rendering for tokenizers without recognized chat control tokens.
    fn render_generic(
        &self,
        g: GenericSpecial,
        messages: &[Value],
        tools: &[Value],
        ending: &Ending<'_>,
    ) -> Result<Rendered, InvalidRequest> {
        let continuing = matches!(ending, Ending::Continue);
        check_continue_last_assistant(continuing, messages)?;
        let mut ids = Vec::with_capacity(messages.len().saturating_mul(32).max(64));
        if let Some(bos) = g.bos {
            ids.push(bos);
        }
        if !tools.is_empty() {
            self.encode_into("System: Available functions:\n", &mut ids);
            for t in tools {
                self.encode_into(&t.to_string(), &mut ids);
                self.encode_into("\n", &mut ids);
            }
        }
        for (i, message) in messages.iter().enumerate() {
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            let text = extract_text_content(message).map_err(at)?;
            let label = match role {
                "system" | "developer" => "System",
                "user" => "User",
                "assistant" => "Assistant",
                "tool" => "Tool",
                _ => unreachable!("validated by message_role"),
            };
            self.encode_into(label, &mut ids);
            self.encode_into(": ", &mut ids);
            self.encode_into(&text, &mut ids);
            if !open {
                self.encode_into("\n", &mut ids);
            }
        }
        match ending {
            Ending::Generate | Ending::Answer | Ending::AnyCall => {
                self.encode_into("Assistant: ", &mut ids);
            }
            Ending::Call(name) => {
                self.encode_into("Assistant: {\"name\":", &mut ids);
                let quoted = serde_json::to_string(name).expect("string JSON encodes");
                self.encode_into(&quoted, &mut ids);
                self.encode_into(",\"arguments\":", &mut ids);
            }
            Ending::Bare | Ending::Continue => {}
        }
        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }
}

fn check_continue_last_assistant(
    continuing: bool,
    messages: &[Value],
) -> Result<(), InvalidRequest> {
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
    Ok(())
}

fn message_role(message: &Value) -> Result<&str, InvalidRequest> {
    let role_value = message.get("role").unwrap_or(&Value::Null);
    let role = role_value
        .as_str()
        .ok_or_else(|| InvalidRequest::expected("role", &one_of(&ROLES), role_value))?;
    if ROLES.contains(&role) {
        Ok(role)
    } else {
        Err(InvalidRequest::expected(
            "role",
            &one_of(&ROLES),
            role_value,
        ))
    }
}

/// Extracts concatenated plain text from an OpenAI message's `content` field.
fn extract_text_content(message: &Value) -> Result<String, InvalidRequest> {
    let mut text = String::new();
    match message.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => text.push_str(s),
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(s) = part.get("text").and_then(Value::as_str) {
                    text.push_str(s);
                }
            }
        }
        Some(other) => {
            return Err(InvalidRequest::expected(
                "content",
                "a string or array of content parts",
                other,
            ));
        }
    }
    Ok(text)
}

/// The thinking of a chat request: its `reasoning_effort`, else
/// `chat_template_kwargs.reasoning_effort`, else off when
/// `chat_template_kwargs.enable_thinking` is false, else [`DEFAULT_EFFORT`]. The effort
/// named `none` turns thinking off; a number is the template's effort, so 0 still thinks
/// briefly. `effort_param` names the `reasoning_effort` field in errors.
pub fn request_thinking(
    effort_param: &str,
    reasoning_effort: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
) -> Result<Thinking, InvalidRequest> {
    request_thinking_with_default(
        effort_param,
        reasoning_effort,
        chat_template_kwargs,
        Thinking::Effort(DEFAULT_EFFORT),
    )
}

/// Like [`request_thinking`], falling back to `default` when the request specifies neither
/// `reasoning_effort` nor `chat_template_kwargs.enable_thinking`.
pub fn request_thinking_with_default(
    effort_param: &str,
    reasoning_effort: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
    default: Thinking,
) -> Result<Thinking, InvalidRequest> {
    let kwarg = |key| {
        chat_template_kwargs
            .and_then(|k| k.get(key))
            .filter(|v| !v.is_null())
    };
    let (param, value) = match reasoning_effort.filter(|v| !v.is_null()) {
        Some(value) => (effort_param, Some(value)),
        None => (
            "chat_template_kwargs.reasoning_effort",
            kwarg("reasoning_effort"),
        ),
    };
    match value {
        Some(Value::String(name)) if matches!(name.trim(), "none" | "off") => Ok(Thinking::Off),
        Some(named) => effort(param, Some(named)).map(Thinking::Effort),
        None => match kwarg("enable_thinking") {
            None => Ok(default),
            Some(Value::Bool(true)) => Ok(match default {
                Thinking::Off => Thinking::Effort(DEFAULT_EFFORT),
                other @ Thinking::Effort(_) => other,
            }),
            Some(Value::Bool(false)) => Ok(Thinking::Off),
            Some(other) => Err(InvalidRequest::expected(
                "chat_template_kwargs.enable_thinking",
                "a boolean",
                other,
            )),
        },
    }
}

/// The highest effort a number may ask for, as `chat_template.jinja` takes it.
const MAX_EFFORT: f64 = 0.99;

/// The thinking effort of a request's field `param`: a name from `chat_template.jinja` or
/// a number from 0 to [`MAX_EFFORT`], or [`DEFAULT_EFFORT`].
pub fn effort(param: &str, value: Option<&Value>) -> Result<f64, InvalidRequest> {
    let names: Vec<&str> = EFFORTS.iter().map(|&(name, _)| name).collect();
    let accepted = format!(
        "a number from 0 to {MAX_EFFORT}, or one of {}",
        one_of(&names)
    );
    let in_range = |v: f64| (0.0..=MAX_EFFORT).contains(&v);
    match value {
        None | Some(Value::Null) => Ok(DEFAULT_EFFORT),
        Some(Value::String(name)) => {
            if let Some(&(_, v)) = EFFORTS.iter().find(|(n, _)| *n == name.trim()) {
                return Ok(v);
            }
            // A number in a string: say so, unless it is out of range anyway.
            let quoted = crate::serve::invalid::quote(name);
            Err(match name.trim().parse::<f64>() {
                Ok(v) if in_range(v) => InvalidRequest::field(
                    param,
                    format!(
                        "got {quoted} (a string); send {} as a JSON number, not a string. \
                         Accepted: {accepted}",
                        name.trim()
                    ),
                ),
                _ => InvalidRequest::field(
                    param,
                    format!("expected {accepted}, got {quoted} (a string)"),
                ),
            })
        }
        Some(number @ Value::Number(n)) => match n.as_f64() {
            Some(v) if in_range(v) => Ok(v),
            _ => Err(InvalidRequest::expected(param, &accepted, number)),
        },
        Some(other) => Err(InvalidRequest::expected(param, &accepted, other)),
    }
}

/// The effort as the template prints it: `0` for zero, else the shortest decimal.
fn effort_text(effort: f64) -> String {
    if effort == 0.0 {
        "0".to_owned()
    } else {
        effort.to_string()
    }
}

/// A string field of `message` that is present and not empty.
fn non_empty<'a>(message: &'a Value, key: &str) -> Option<&'a str> {
    message
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

/// Fallback scan for a tool call id that appeared after its tool message.
fn tool_name<'a>(messages: &'a [Value], id: &str) -> Option<&'a str> {
    messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .filter_map(|m| m.get("tool_calls").and_then(Value::as_array))
        .flatten()
        .find(|call| call.get("id").and_then(Value::as_str) == Some(id))
        .and_then(|call| call.get("function"))
        .and_then(|func| func.get("name"))
        .and_then(Value::as_str)
}

/// One block of a message's content.
enum Part<'a> {
    Text(&'a str),
    Image(&'a Value),
    Video(&'a Value),
}

/// The parts of a message's content, a block each; an empty string is left out when
/// `skip_empty`.
fn parts(message: &Value, skip_empty: bool) -> Result<Vec<Part<'_>>, InvalidRequest> {
    match message.get("content") {
        Some(Value::String(text)) if text.is_empty() && skip_empty => Ok(Vec::new()),
        Some(Value::String(text)) => Ok(vec![Part::Text(text.as_str())]),
        Some(Value::Array(parts)) => parts
            .iter()
            .enumerate()
            .map(|(j, part)| content_part(part).map_err(|e| e.within(format_args!("content[{j}]"))))
            .collect(),
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(other) => Err(InvalidRequest::expected(
            "content",
            "a string or an array of content parts",
            other,
        )),
    }
}

/// The content part types a chat message takes.
const PART_TYPES: [&str; 8] = [
    "text",
    "input_text",
    "image_url",
    "input_image",
    "image",
    "video",
    "video_url",
    "input_video",
];

/// One content part: text, an image, or video; audio is refused.
fn content_part(part: &Value) -> Result<Part<'_>, InvalidRequest> {
    if let Value::String(text) = part {
        return Ok(Part::Text(text));
    }
    let kind = part.get("type").unwrap_or(&Value::Null);
    match kind.as_str() {
        _ if kind.is_null() => Ok(Part::Text(
            part.get("text").and_then(Value::as_str).unwrap_or(""),
        )),
        Some("text" | "input_text") => Ok(Part::Text(
            part.get("text").and_then(Value::as_str).unwrap_or(""),
        )),
        Some("image" | "input_image" | "image_url") => Ok(Part::Image(part)),
        Some("video" | "video_url" | "input_video") => Ok(Part::Video(part)),
        Some(audio @ ("audio" | "input_audio" | "audio_url")) => Err(InvalidRequest::field(
            "type",
            format!(
                "{audio:?} is not supported: this server reads text, images, and video, not audio"
            ),
        )),
        _ => Err(InvalidRequest::expected("type", &one_of(&PART_TYPES), kind)),
    }
}

/// Validates forced tool-call endings (`Ending::Call`, `Ending::AnyCall`) against `tools`.
fn validate_tool_ending(tools: &[Value], ending: &Ending<'_>) -> Result<(), InvalidRequest> {
    match *ending {
        Ending::Call(name) => {
            if !tools
                .iter()
                .any(|tool| tool_function_name(tool) == Some(name))
            {
                let names: Vec<&str> = tools.iter().filter_map(tool_function_name).collect();
                let declared = if names.is_empty() {
                    "the request declares no tools".to_owned()
                } else {
                    format!("the request's tools are {}", one_of(&names))
                };
                return Err(InvalidRequest::field(
                    "tool_choice",
                    format!(
                        "names the tool {}, which is not declared; {declared}",
                        crate::serve::invalid::quote(name)
                    ),
                ));
            }
        }
        Ending::AnyCall if tools.is_empty() => {
            return Err(InvalidRequest::field(
                "tool_choice",
                "requires a tool call, but the request declares no tools",
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Formats a tool call body in Qwen 4 XML form (`<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n`).
fn format_xml_tool_call(name: &str, args: &Map<String, Value>) -> String {
    use std::fmt::Write as _;
    let mut keys: Vec<&String> = args.keys().collect();
    keys.sort();
    let mut out = format!("<function={name}>\n");
    for key in keys {
        let val = &args[key];
        let rendered = match val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let _ = writeln!(out, "<parameter={key}>\n{rendered}\n</parameter>");
    }
    out.push_str("</function>\n");
    out
}

/// The function name of a declared tool.
pub fn tool_function_name(tool: &Value) -> Option<&str> {
    tool.get("function")
        .unwrap_or(tool)
        .get("name")
        .and_then(Value::as_str)
}

/// The declaration of one tool, with the template's keys.
fn tool_spec(tool: &Value) -> Result<Value, InvalidRequest> {
    let function = tool.get("function").unwrap_or(tool);
    let name = tool_function_name(tool).ok_or_else(|| {
        let param = if tool.get("function").is_some() {
            "function.name"
        } else {
            "name"
        };
        match function.get("name") {
            None => InvalidRequest::missing(param, "the function's name as a string"),
            Some(other) => InvalidRequest::expected(param, "a string", other),
        }
    })?;
    let description = function
        .get("description")
        .filter(|d| !is_empty(d))
        .cloned()
        .unwrap_or_else(|| Value::String(String::new()));
    let parameters = function
        .get("parameters")
        .filter(|p| !is_empty(p))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let kind = tool
        .get("type")
        .filter(|t| !is_empty(t))
        .cloned()
        .unwrap_or_else(|| Value::String("function".to_owned()));
    let mut spec = Map::new();
    spec.insert("description".to_owned(), description);
    spec.insert("name".to_owned(), Value::String(name.to_owned()));
    spec.insert("parameters".to_owned(), parameters);
    spec.insert("type".to_owned(), kind);
    Ok(Value::Object(spec))
}

/// Jinja's falsy values among JSON ones.
fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        Value::Number(_) => false,
    }
}

/// The name and argument object of an assistant tool call.
fn tool_call(call: &Value) -> Result<(&str, Map<String, Value>), InvalidRequest> {
    let function = call.get("function").ok_or_else(|| {
        InvalidRequest::missing(
            "function",
            "an object with the function's name and arguments",
        )
    })?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| match function.get("name") {
            None => InvalidRequest::missing("function.name", "a string"),
            Some(other) => InvalidRequest::expected("function.name", "a string", other),
        })?;
    let args = match function.get("arguments") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::String(s)) if s.trim().is_empty() => Value::Object(Map::new()),
        Some(Value::String(s)) => serde_json::from_str(s).map_err(|e| {
            InvalidRequest::field(
                "function.arguments",
                format!("expected a JSON object in a string, but it is not JSON: {e}"),
            )
        })?,
        Some(other) => other.clone(),
    };
    match args {
        Value::Object(args) => Ok((name, args)),
        other => Err(InvalidRequest::expected(
            "function.arguments",
            "a JSON object, or a string that holds one",
            &other,
        )),
    }
}

/// Compact JSON with every object's keys sorted, as the template's
/// `tojson(sort_keys=true, separators=(",", ":"))` writes it, streaming directly into a
/// byte buffer without cloning the JSON tree.
#[must_use]
pub fn canonical_json(value: &Value) -> String {
    let mut out = Vec::with_capacity(128);
    write_canonical(value, &mut out);
    String::from_utf8(out).expect("serde_json emits valid UTF-8")
}

fn write_canonical(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Object(map) => write_canonical_map(map, out),
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_canonical(item, out);
            }
            out.push(b']');
        }
        other => {
            let _ = serde_json::to_writer(out, other);
        }
    }
}

fn write_canonical_map(map: &Map<String, Value>, out: &mut Vec<u8>) {
    out.push(b'{');
    // Check whether keys are already in sorted order (always true when `serde_json` uses
    // `BTreeMap`, i.e., without `preserve_order`), avoiding even a temporary ref slice.
    let mut sorted = true;
    let mut prev: Option<&str> = None;
    for k in map.keys() {
        if let Some(p) = prev
            && k.as_str() < p
        {
            sorted = false;
            break;
        }
        prev = Some(k.as_str());
    }
    if sorted {
        for (i, (k, v)) in map.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            let _ = serde_json::to_writer(&mut *out, k);
            out.push(b':');
            write_canonical(v, out);
        }
    } else {
        let mut entries: Vec<(&String, &Value)> = map.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (i, (k, v)) in entries.into_iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            let _ = serde_json::to_writer(&mut *out, k);
            out.push(b':');
            write_canonical(v, out);
        }
    }
    out.push(b'}');
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;

    /// The checkpoint's tokenizer, from `SIPHON_MODEL`.
    pub(crate) fn vocab() -> Vocab {
        let dir = std::env::var_os("SIPHON_MODEL").expect("set SIPHON_MODEL to the checkpoint");
        Vocab::load(Path::new(&dir)).unwrap()
    }

    /// An in-memory byte-level BPE [`Vocab`] with Inkling's special tokens, usable in unit
    /// tests and microbenchmarks without needing `SIPHON_MODEL`.
    pub(crate) fn synthetic_vocab() -> Vocab {
        use tokenizers::{
            AddedToken, Tokenizer,
            models::bpe::{BPE, Vocab as BpeVocab},
            pre_tokenizers::byte_level::ByteLevel,
        };

        let inv = byte_level_inverse();
        let mut byte_to_char = ['\0'; 256];
        for (code, &byte) in inv.iter().enumerate() {
            if byte != u16::MAX {
                byte_to_char[usize::from(byte)] = char::from_u32(code as u32).unwrap();
            }
        }
        let mut map = BpeVocab::default();
        for b in 0..=255u8 {
            map.insert(byte_to_char[usize::from(b)].to_string(), u32::from(b));
        }
        let extra = [
            "Hello",
            "Ġworld",
            "Ġthe",
            "Ġquick",
            "Ġbrown",
            "Ġfox",
            "Ġjumps",
            "Ġover",
            "Ġlazy",
            "Ġdog",
            "get_weather",
            "Paris",
            "name",
            "args",
            "city",
            "Plan",
            "Think",
        ];
        for (i, tok) in extra.iter().enumerate() {
            map.insert((*tok).to_owned(), 256 + i as u32);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(map, Vec::new())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        let bl = ByteLevel::default().add_prefix_space(false);
        tokenizer.with_pre_tokenizer(Some(bl));
        tokenizer.with_decoder(Some(bl));
        let specials = [
            "<|endoftext|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool_text|>",
            "<|content_tool_error|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
        ];
        let added: Vec<AddedToken> = specials
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        let _ = tokenizer.add_special_tokens(added);
        Vocab::from_tokenizer(tokenizer).unwrap()
    }

    #[test]
    fn byte_table_matches_hf_tokenizer_decode() {
        let vocab = synthetic_vocab();
        assert!(vocab.byte_table.is_some());
        let samples = [
            "Hello, 世界 🦀! Line 1\nLine 2\t\"quoted\" \\slash\\",
            "café naïve résumé 日本語 한국어 🚀🔥",
            "",
            "   \n\r\t  ",
        ];
        for sample in samples {
            let ids = vocab.encode(sample);
            let fast = vocab.decode(&ids);
            let hf = vocab.decode_hf(&ids);
            assert_eq!(fast, hf);
            assert_eq!(fast, sample);
        }
        // Special tokens and invalid raw UTF-8 byte sequences also match HF decode.
        let s = vocab.special;
        let mixed = [
            s.message_model,
            s.content_text,
            u32::from(b'A'),
            0xFF,
            u32::from(b'B'),
            0xF0,
            0x9F,
            0xA6,
            0x80,
            s.end_message,
            999_999, // unknown id
        ];
        assert_eq!(vocab.decode(&mixed), vocab.decode_hf(&mixed));
        assert!(vocab.is_special(s.message_model));
        assert!(vocab.is_special(s.end_message));
        assert!(!vocab.is_special(u32::from(b'A')));
        assert!(!vocab.is_special(999_999));
    }

    #[test]
    fn render_prompt_indexes_many_tool_calls() {
        let vocab = synthetic_vocab();
        let mut messages = vec![json!({"role": "user", "content": "Run 100 tools."})];
        for i in 0..100 {
            let id = format!("call_{i}");
            messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            }));
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": "sunny"
            }));
        }
        let ids = vocab.render(&messages, &[], 0.0).unwrap();
        let decoded = vocab.decode(&ids);
        assert_eq!(
            decoded
                .matches("<|message_tool|>get_weather<|content_text|>sunny")
                .count(),
            100
        );
    }

    #[test]
    fn benchmark_canonical_json_vs_deep_clone() {
        fn old_canonical(value: &Value) -> String {
            fn sorted(value: &Value) -> Value {
                match value {
                    Value::Object(map) => {
                        let mut keys: Vec<&String> = map.keys().collect();
                        keys.sort();
                        Value::Object(
                            keys.into_iter()
                                .map(|k| (k.clone(), sorted(&map[k])))
                                .collect(),
                        )
                    }
                    Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
                    other => other.clone(),
                }
            }
            sorted(value).to_string()
        }

        let tools: Value = Value::Array(
            (0..20)
                .map(|i| {
                    json!({
                        "type": "function",
                        "name": format!("tool_{i}"),
                        "description": "Reads or writes files in the workspace with validation.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string", "description": "Absolute path"},
                                "limit": {"type": "integer", "default": 200},
                                "flags": {"type": "array", "items": {"type": "string"}}
                            },
                            "required": ["path"]
                        }
                    })
                })
                .collect(),
        );
        assert_eq!(canonical_json(&tools), old_canonical(&tools));

        let iters = 500u32;
        let t0 = std::time::Instant::now();
        let mut old_bytes = 0usize;
        for _ in 0..iters {
            old_bytes += old_canonical(&tools).len();
        }
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let t1 = std::time::Instant::now();
        let mut new_bytes = 0usize;
        for _ in 0..iters {
            new_bytes += canonical_json(&tools).len();
        }
        let new_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        assert_eq!(old_bytes, new_bytes);
        eprintln!(
            "canonical_json (20 tools): old={old_us:.1} us, new={new_us:.1} us ({:.2}x)",
            old_us / new_us.max(1e-9)
        );
    }

    #[test]
    fn effort_names_numbers_and_default() {
        let effort = |value: Option<&Value>| effort("reasoning_effort", value);
        assert_eq!(effort(None).unwrap(), 0.9);
        assert_eq!(effort(Some(&json!("medium"))).unwrap(), 0.7);
        assert_eq!(effort(Some(&json!(0))).unwrap(), 0.0);
        assert!(effort(Some(&json!(1.0))).is_err());
        assert!(effort(Some(&json!("huge"))).is_err());
        assert_eq!(effort_text(0.0), "0");
        assert_eq!(effort_text(0.9), "0.9");
        assert_eq!(effort_text(0.99), "0.99");
    }

    #[test]
    fn request_thinking_and_enable_thinking() {
        let off = json!({"enable_thinking": false});
        let on = json!({"enable_thinking": true});
        let thinking = |effort: Option<Value>, kwargs: &Value| {
            request_thinking("reasoning_effort", effort.as_ref(), Some(kwargs)).unwrap()
        };
        let default = Thinking::Effort(DEFAULT_EFFORT);
        assert_eq!(
            request_thinking("reasoning_effort", None, None).unwrap(),
            default
        );
        assert_eq!(thinking(None, &off), Thinking::Off);
        assert_eq!(thinking(None, &on), default);
        assert_eq!(thinking(Some(json!("none")), &on), Thinking::Off);
        assert_eq!(thinking(Some(json!(" none ")), &on), Thinking::Off);
        assert_eq!(thinking(Some(json!(0)), &off), Thinking::Effort(0.0));
        assert_eq!(thinking(Some(json!("low")), &off), Thinking::Effort(0.2));
        assert_eq!(thinking(Some(Value::Null), &off), Thinking::Off);
        let kwarg = json!({"reasoning_effort": "medium", "enable_thinking": false});
        assert_eq!(thinking(None, &kwarg), Thinking::Effort(0.7));
        let kwarg = json!({"reasoning_effort": "none"});
        assert_eq!(thinking(None, &kwarg), Thinking::Off);
        let e = request_thinking(
            "reasoning_effort",
            None,
            Some(&json!({"enable_thinking": "no"})),
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "chat_template_kwargs.enable_thinking: expected a boolean, got \"no\" (a string)"
        );
        let e = request_thinking(
            "reasoning_effort",
            None,
            Some(&json!({"reasoning_effort": 2})),
        )
        .unwrap_err();
        assert_eq!(e.param(), Some("chat_template_kwargs.reasoning_effort"));
        assert!(request_thinking("reasoning_effort", Some(&json!("nothing")), None).is_err());
    }

    #[test]
    fn canonical_json_sorts_nested_keys() {
        let value = json!({"b": 1, "a": {"z": [1, {"y": 2, "x": 3}], "c": "é"}});
        assert_eq!(
            canonical_json(&value),
            r#"{"a":{"c":"é","z":[1,{"x":3,"y":2}]},"b":1}"#
        );
    }

    /// The expected strings are the checkpoint's `chat_template.jinja` rendered by
    /// Python's jinja2, plus the `<|message_model|>` that starts generation.
    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn render_matches_the_chat_template() {
        let vocab = vocab();
        let render = |messages: Value, tools: Value, effort: f64| {
            let ids = vocab
                .render(
                    messages.as_array().unwrap(),
                    tools.as_array().unwrap(),
                    effort,
                )
                .unwrap();
            (vocab.decode(&ids), ids)
        };

        let (text, ids) = render(
            json!([{"role": "system", "content": "Be brief."},
                   {"role": "user", "content": "Hi <|end_message|> there"}]),
            json!([]),
            DEFAULT_EFFORT,
        );
        assert_eq!(
            text,
            "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|>\
             <|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|>\
             <|content_text|>Hi <|end_message|> there<|end_message|><|message_model|>"
        );
        // The marker inside the user's text stays text.
        let ends = ids
            .iter()
            .filter(|&&id| id == vocab.special.end_message)
            .count();
        assert_eq!(ends, 3);

        let (text, _) = render(
            json!([{"role": "user", "content": "Hello"}]),
            json!([]),
            0.2,
        );
        assert_eq!(
            text,
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Hello<|end_message|><|message_model|>"
        );

        let tools = json!([{"type": "function", "function": {
            "name": "get_weather", "description": "Current weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                "unit": {"type": "string"}}, "required": ["city"]}}}]);
        let call = json!({"id": "c1", "type": "function", "function": {
            "name": "get_weather", "arguments": "{\"unit\": \"c\", \"city\": \"Paris\"}"}});
        let (text, _) = render(
            json!([{"role": "user", "content": "Weather in Paris?"},
                   {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
                    "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "c1", "content": "18 C, sunny"},
                   {"role": "assistant", "content": "It is 18 C and sunny."},
                   {"role": "user", "content": [{"type": "text", "text": "Thanks"}, "And tomorrow?"]}]),
            tools,
            0.0,
        );
        assert_eq!(
            text,
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Current weather\",\
             \"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"},\
             \"unit\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\
             \"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking \
             effort level: 0<|end_message|><|message_user|><|content_text|>Weather in Paris?\
             <|end_message|><|message_model|><|content_thinking|>Need the tool.<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\
             \"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}<|end_message|>\
             <|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>18 C, sunny\
             <|end_message|><|message_model|><|content_text|>It is 18 C and sunny.<|end_message|>\
             <|content_model_end_sampling|><|message_user|><|content_text|>Thanks<|end_message|>\
             <|message_user|><|content_text|>And tomorrow?<|end_message|><|message_model|>"
        );
    }

    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn render_endings() {
        let vocab = vocab();
        let tools = [json!({"type": "function", "function": {"name": "get_weather"}})];
        let user = json!({"role": "user", "content": "Hi"});
        let text = |messages: &[Value], ending| {
            vocab.decode(&vocab.render_to(messages, &tools, 0.0, &ending).unwrap())
        };
        let head = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"\",\
                    \"name\":\"get_weather\",\"parameters\":{},\"type\":\"function\"}]\
                    <|end_message|><|message_system|><|content_text|>Thinking effort level: 0\
                    <|end_message|><|message_user|><|content_text|>Hi<|end_message|>";
        let alone = std::slice::from_ref(&user);
        assert_eq!(text(alone, Ending::Bare), head);
        assert_eq!(
            text(alone, Ending::Answer),
            format!(
                "{head}<|message_model|><|content_thinking|>Respond directly.<|end_message|>\
                 <|message_model|>"
            )
        );
        let generate = |thinking: Thinking, tools: &[Value]| {
            matches!(thinking.ending(Ending::Generate, tools), Ending::Generate)
        };
        assert!(matches!(
            Thinking::Off.ending(Ending::Generate, &[]),
            Ending::Answer
        ));
        assert!(generate(Thinking::Off, &tools));
        assert!(generate(Thinking::Effort(0.0), &[]));
        assert!(matches!(
            Thinking::Off.ending(Ending::Continue, &[]),
            Ending::Continue
        ));
        assert_eq!(
            text(alone, Ending::AnyCall),
            format!("{head}<|message_model|><|content_invoke_tool_json|>")
        );
        assert_eq!(
            text(alone, Ending::Call("get_weather")),
            format!("{head}<|message_model|>get_weather<|content_invoke_tool_json|>")
        );
        let partial = json!({"role": "assistant", "reasoning_content": "Hm.",
                             "content": "def f():"});
        assert_eq!(
            text(&[user.clone(), partial], Ending::Continue),
            format!(
                "{head}<|message_model|><|content_thinking|>Hm.<|end_message|>\
                 <|message_model|><|content_text|>def f():"
            )
        );
        let empty = json!({"role": "assistant", "content": null});
        assert_eq!(
            text(&[user.clone(), empty], Ending::Continue),
            format!("{head}<|message_model|><|content_text|>")
        );
        assert!(
            vocab
                .render_to(alone, &tools, 0.0, &Ending::Continue)
                .is_err()
        );
        assert!(
            vocab
                .render_to(alone, &tools, 0.0, &Ending::Call("other"))
                .is_err()
        );
    }

    #[test]
    fn encode_cache_hits_and_evicts_cleanly() {
        let mut cache = EncodeCache::default();
        let big_a = "alpha ".repeat(80);
        let big_b = "beta ".repeat(80);
        let ha = EncodeCache::hash_text(&big_a);
        let hb = EncodeCache::hash_text(&big_b);

        let mut out = Vec::new();
        assert!(!cache.get_into(ha, &big_a, &mut out));
        cache.insert(ha, &big_a, &[10, 20, 30]);
        cache.insert(hb, &big_b, &[40, 50]);

        assert!(cache.get_into(ha, &big_a, &mut out));
        assert_eq!(out, vec![10, 20, 30]);
        assert!(cache.get_into(hb, &big_b, &mut out));
        assert_eq!(out, vec![10, 20, 30, 40, 50]);

        // Duplicate insert updates without inflating byte accounting.
        let bytes_before = cache.bytes;
        cache.insert(ha, &big_a, &[10, 20, 30]);
        assert_eq!(cache.bytes, bytes_before);
    }

    #[test]
    fn mistral5_tekken_chat_and_think_parsing() {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut vocab_entries = Vec::new();
        for b in 0u8..128 {
            let c0 = T[(b >> 2) as usize] as char;
            let c1 = T[((b & 0x3) << 4) as usize] as char;
            vocab_entries.push(serde_json::json!({
                "rank": u32::from(b),
                "token_bytes": format!("{c0}{c1}==")
            }));
        }
        let tekken_json = serde_json::json!({
            "config": {
                "default_num_special_tokens": 100,
                "default_vocab_size": 228,
                "version": "v15"
            },
            "vocab": vocab_entries,
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
                {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false},
                {"rank": 35, "token_str": "[/THINK]", "is_control": false},
                {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
                {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
            ]
        });
        let tok = TekkenTokenizer::from_json_str(&tekken_json.to_string()).expect("tekken");
        let vocab = Vocab::from_tekken(tok);
        assert_eq!(vocab.stop_ids(), vec![2]);
        assert_eq!(vocab.think_ids(), Some((34, 35)));

        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
        ];
        let ids = vocab.render(&msgs, &[], 0.2).expect("render");
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 17);
        assert!(ids.contains(&36));
        assert!(ids.contains(&3));
        assert_eq!(*ids.last().unwrap(), 4);

        // Verify `[THINK]plan[/THINK]answer</s>` splits cleanly into reasoning + content.
        let mut generated = vec![34u32];
        generated.extend(vocab.encode("plan"));
        generated.push(35);
        generated.extend(vocab.encode("answer"));
        generated.push(2);
        let mut parser = crate::serve::parse::Parser::new(&vocab, &Ending::Generate);
        let mut delta = parser.push(&vocab, &generated);
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.reasoning, "plan");
        assert_eq!(delta.content, "answer");
    }

    #[test]
    fn muse_glimmer_thinking_off_and_strength_buckets() {
        let proto = ChatProtocol::MuseGlimmer(MuseGlimmerSpecial {
            begin_of_text: 200_000,
            end_of_text: Some(200_001),
            start: 200_022,
            message: 200_023,
            eot: 200_008,
            eom: 200_007,
        });
        assert!(matches!(
            Thinking::Off.ending_for(proto, Ending::Generate, &[]),
            Ending::Answer
        ));
        let tool = vec![json!({"type": "function", "function": {"name": "ping"}})];
        assert!(matches!(
            Thinking::Off.ending_for(proto, Ending::Generate, &tool),
            Ending::Generate
        ));
    }

    #[test]
    fn muse_glimmer_multimodal_user_renders_image_patch_tokens() {
        use base64::Engine as _;
        use image::{ImageFormat, Rgb, RgbImage};
        use siphon::muse_glimmer_vision::MuseGlimmerVisionConfig;
        use tokenizers::{
            AddedToken,
            models::bpe::{BPE, Vocab as BpeVocab},
            pre_tokenizers::byte_level::ByteLevel,
        };

        use crate::serve::vision::{DEFAULT_MAX_IMAGES, VisionProcessor};

        let inv = byte_level_inverse();
        let mut byte_to_char = ['\0'; 256];
        for (code, &byte) in inv.iter().enumerate() {
            if byte != u16::MAX {
                byte_to_char[usize::from(byte)] = char::from_u32(code as u32).unwrap();
            }
        }
        let mut map = BpeVocab::default();
        for b in 0..=255u8 {
            map.insert(byte_to_char[usize::from(b)].to_string(), u32::from(b));
        }
        let bpe = BPE::builder()
            .vocab_and_merges(map, Vec::new())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        let bl = ByteLevel::default().add_prefix_space(false);
        tok.with_pre_tokenizer(Some(bl));
        tok.with_decoder(Some(bl));
        let specials = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|eom|>",
            "<|image_start|>",
            "<|image_end|>",
            "<|patch|>",
        ];
        let added: Vec<AddedToken> = specials
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        let _ = tok.add_special_tokens(added);
        let img_start_id = tok.token_to_id("<|image_start|>").unwrap();
        let img_end_id = tok.token_to_id("<|image_end|>").unwrap();
        let patch_id = tok.token_to_id("<|patch|>").unwrap();

        let cfg_json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":{patch_id},"video_token_id":200091,"out_hidden_size":6144,"projector_hidden_size":4096,"text_config":{{"hidden_size":6656,"rms_norm_eps":1e-5}},"vision_config":{{"hidden_size":1536,"intermediate_size":8960,"num_hidden_layers":50,"num_attention_heads":16,"patch_size":14,"patch_temporal":2,"merge_size":2,"pos_emb_height":32,"pos_emb_width":32}}}}"#
        );
        let tok_json = format!(
            r#"{{"added_tokens":[{{"id":{img_start_id},"content":"<|image_start|>"}},{{"id":{img_end_id},"content":"<|image_end|>"}},{{"id":{patch_id},"content":"<|patch|>"}}]}}"#
        );
        let cfg = MuseGlimmerVisionConfig::from_json_str(&cfg_json, None, Some(&tok_json))
            .unwrap()
            .with_max_pixels(1_000_000);
        let proc = VisionProcessor::MuseGlimmer(cfg);
        let vision = Vision::new(Box::new(proc), 28, patch_id, 1_000_000, DEFAULT_MAX_IMAGES);

        let mut vocab = Vocab::from_tokenizer(tok).expect("muse_glimmer vocab");
        vocab.set_vision(Some(vision));

        let img = RgbImage::from_pixel(56, 28, Rgb([20, 40, 60]));
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, ImageFormat::Png).unwrap();
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        );

        let msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "Describe this image."}
            ]
        })];
        let rendered = vocab
            .render_prompt(&msgs, &[], 0.9, &Ending::Generate)
            .expect("render muse_glimmer with image");
        assert_eq!(rendered.images.len(), 1);
        let pi = &rendered.images[0];
        assert_eq!(pi.image.grid, [1, 2, 4]);
        assert_eq!(pi.image.tokens(), 2);
        assert_eq!(rendered.ids[pi.offset - 1], img_start_id);
        assert_eq!(&rendered.ids[pi.positions()], &[patch_id, patch_id]);
        assert_eq!(rendered.ids[pi.offset + 2], img_end_id);
    }
}
