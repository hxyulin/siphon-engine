//! Generated token ids to OpenAI message parts across supported chat protocols
//! (Inkling 2, ChatML / Qwen 3 & 4, and Llama 3 Instruct).
//!
//! For Inkling, the model writes blocks opened by `<|message_model|>`, an optional name,
//! and a content-kind token, and closed by `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>reasoning<|end_message|>
//! <|message_model|><|content_text|>visible text<|end_message|>
//! <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
//! ```
//!
//! Every marker is one special token, so the parser switches state on ids and decodes
//! only the text between them.

use serde_json::Value;

use crate::serve::chat::{
    ChatMlSpecial, ChatProtocol, DeepSeekSpecial, Ending, Mistral5Special, MuseGlimmerSpecial,
    Special, Vocab,
};

/// One tool call the model made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// The call's argument object as JSON text.
    pub arguments: String,
}

/// One step of a streamed tool call, in the order the model wrote them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolPart {
    /// A call opens, with its name.
    Start(String),
    /// A piece of the open call's arguments. A call's pieces join to its
    /// [`ToolCall::arguments`].
    Arguments(String),
    /// The open call ends.
    End,
}

/// The text and tool calls that some ids added.
#[derive(Debug, Default)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
    /// The calls that ended, whole.
    pub tool_calls: Vec<ToolCall>,
    /// The steps of the calls that opened, grew or ended.
    pub tool_parts: Vec<ToolPart>,
}

impl Delta {
    /// Empties all fields while keeping their allocated capacities for reuse.
    pub fn clear(&mut self) {
        self.content.clear();
        self.reasoning.clear();
        self.tool_calls.clear();
        self.tool_parts.clear();
    }

    /// Adds `part`, joining an arguments piece to one just before it.
    pub fn tool_part(&mut self, part: ToolPart) {
        if let (ToolPart::Arguments(new), Some(ToolPart::Arguments(last))) =
            (&part, self.tool_parts.last_mut())
        {
            last.push_str(new);
            return;
        }
        self.tool_parts.push(part);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// After `<|message_model|>`: the ids before the content kind are the block's name.
    Header,
    /// Inside a text block, or between blocks.
    Text,
    Thinking,
    Tool,
}

/// How far the parser has read an open tool block's payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scan {
    /// The text so far can still open `{"name":"..","args":{`.
    Head,
    /// The text opens no call that can stream; the block is parsed whole at its end.
    Whole,
    /// Inside the argument object, which streams: its nesting depth, and whether a string
    /// or an escape in one is open.
    Args {
        depth: usize,
        string: bool,
        escape: bool,
    },
    /// After the argument object.
    Tail,
}

/// Parses one generation, fed a few ids at a time.
#[derive(Clone)]
pub struct Parser {
    protocol: ChatProtocol,
    state: State,
    header: Vec<u32>,
    tool: Vec<u32>,
    tool_name: Vec<u32>,
    /// Forced function name from `Ending::Call(name)` on non-Inkling protocols whose prompts
    /// prefill the function header before the generated tokens begin.
    forced_tool: Option<String>,
    /// The open tool block's text, and the part of it before its arguments.
    tool_text: Detokenizer,
    tool_scratch: String,
    tool_head: String,
    scan: Scan,
    /// The streaming call's name and its arguments so far.
    call_name: String,
    call_arguments: String,
    content: Detokenizer,
    reasoning: Detokenizer,
    reasoning_tokens: usize,
    /// True while skipping optional `[CALL_ID]...` tokens between `[TOOL_CALLS]name` and `[ARGS]`.
    mistral_in_call_id: bool,
    /// Held `<` token in DeepSeek `State::Text` so `<` + `｜DSML｜` enters `State::Tool` cleanly
    /// without leaking `<` into visible content.
    deepseek_pending_lt: Option<u32>,
    /// Decoded text accumulated for the open DeepSeek DSML tool block to detect closing tags.
    deepseek_tool_buf: String,
}

impl Parser {
    /// A parser for ids generated after a prompt that ends as `ending` says.
    pub fn new(vocab: &Vocab, ending: &Ending<'_>) -> Self {
        let (state, tool_name) = match vocab.protocol {
            ChatProtocol::Inkling(_) => match ending {
                Ending::Generate | Ending::Answer | Ending::Bare => (State::Header, Vec::new()),
                Ending::AnyCall => (State::Tool, Vec::new()),
                Ending::Continue => (State::Text, Vec::new()),
                Ending::Call(name) => (State::Tool, vocab.encode(name)),
            },
            ChatProtocol::ChatMl(c) => {
                let starts_thinking = c.think_start.is_some();
                match ending {
                    Ending::Generate | Ending::Bare => (
                        if starts_thinking {
                            State::Thinking
                        } else {
                            State::Text
                        },
                        Vec::new(),
                    ),
                    Ending::Answer | Ending::Continue => (State::Text, Vec::new()),
                    Ending::AnyCall => (State::Tool, Vec::new()),
                    Ending::Call(name) => (State::Tool, vocab.encode(name)),
                }
            }
            ChatProtocol::DeepSeek(d) => {
                let starts_thinking = d.think_start.is_some();
                match ending {
                    Ending::Generate | Ending::Bare => (
                        if starts_thinking {
                            State::Thinking
                        } else {
                            State::Text
                        },
                        Vec::new(),
                    ),
                    Ending::Answer | Ending::Continue => (State::Text, Vec::new()),
                    Ending::AnyCall => (State::Tool, Vec::new()),
                    Ending::Call(name) => (State::Tool, vocab.encode(name)),
                }
            }
            ChatProtocol::Mistral5(_) => match ending {
                Ending::Generate | Ending::Answer | Ending::Bare | Ending::Continue => {
                    (State::Text, Vec::new())
                }
                Ending::AnyCall => (State::Header, Vec::new()),
                Ending::Call(name) => (State::Tool, vocab.encode(name)),
            },
            ChatProtocol::MuseGlimmer(_) => match ending {
                Ending::Generate | Ending::Bare | Ending::AnyCall => (State::Header, Vec::new()),
                Ending::Answer | Ending::Continue => (State::Text, Vec::new()),
                Ending::Call(name) => (State::Tool, vocab.encode(name)),
            },
            ChatProtocol::Llama3(_) | ChatProtocol::Gemma(_) | ChatProtocol::Generic(_) => {
                match ending {
                    Ending::Generate | Ending::Answer | Ending::Bare | Ending::Continue => {
                        (State::Text, Vec::new())
                    }
                    Ending::AnyCall => (State::Tool, Vec::new()),
                    Ending::Call(name) => (State::Tool, vocab.encode(name)),
                }
            }
        };
        let forced_tool = match (vocab.protocol, ending) {
            (ChatProtocol::Inkling(_), _) => None,
            (_, Ending::Call(name)) => Some((*name).to_owned()),
            _ => None,
        };
        Self {
            protocol: vocab.protocol,
            state,
            header: Vec::new(),
            tool: Vec::new(),
            tool_name,
            forced_tool,
            tool_text: Detokenizer::default(),
            tool_scratch: String::new(),
            tool_head: String::new(),
            scan: Scan::Head,
            call_name: String::new(),
            call_arguments: String::new(),
            content: Detokenizer::default(),
            reasoning: Detokenizer::default(),
            reasoning_tokens: 0,
            mistral_in_call_id: false,
            deepseek_pending_lt: None,
            deepseek_tool_buf: String::new(),
        }
    }

    /// Ids inside thinking blocks so far.
    #[must_use]
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Parses `ids` and returns what they added.
    pub fn push(&mut self, vocab: &Vocab, ids: &[u32]) -> Delta {
        let mut delta = Delta::default();
        self.push_into(vocab, ids, &mut delta);
        delta
    }

    /// Parses `ids`, appending directly into `delta` to avoid per-token allocations.
    pub fn push_into(&mut self, vocab: &Vocab, ids: &[u32], delta: &mut Delta) {
        match self.protocol {
            ChatProtocol::Inkling(s) => self.push_inkling(s, vocab, ids, delta),
            ChatProtocol::ChatMl(c) => self.push_chatml(c, vocab, ids, delta),
            ChatProtocol::Llama3(l) => {
                self.push_simple(l.eot_id, l.end_of_text, None, None, vocab, ids, delta);
            }
            ChatProtocol::Gemma(g) => {
                self.push_simple(g.end_of_turn, g.eos, None, None, vocab, ids, delta);
            }
            ChatProtocol::DeepSeek(d) => {
                self.push_deepseek(d, vocab, ids, delta);
            }
            ChatProtocol::Mistral5(m) => {
                self.push_mistral5(m, vocab, ids, delta);
            }
            ChatProtocol::MuseGlimmer(m) => {
                self.push_muse_glimmer(m, vocab, ids, delta);
            }
            ChatProtocol::Generic(g) => {
                self.push_simple(g.eos, None, g.think_start, g.think_end, vocab, ids, delta);
            }
        }
    }

    fn push_inkling(&mut self, s: Special, vocab: &Vocab, ids: &[u32], delta: &mut Delta) {
        for &id in ids {
            if id == s.message_model {
                self.end_tool(vocab, delta);
                self.state = State::Header;
                self.header.clear();
            } else if id == s.content_text
                || id == s.content_invoke_tool_text
                || id == s.content_tool_error
            {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if id == s.content_thinking {
                self.end_tool(vocab, delta);
                self.state = State::Thinking;
            } else if id == s.content_invoke_tool_json {
                self.end_tool(vocab, delta);
                self.state = State::Tool;
                self.tool_name = std::mem::take(&mut self.header);
            } else if id == s.end_message || id == s.content_model_end_sampling {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if vocab.is_special(id) {
                // Other markers carry no text.
            } else {
                match self.state {
                    State::Header => self.header.push(id),
                    State::Text => self.content.push_into(vocab, id, &mut delta.content),
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => {
                        self.tool.push(id);
                        let mut scratch = std::mem::take(&mut self.tool_scratch);
                        scratch.clear();
                        self.tool_text.push_into(vocab, id, &mut scratch);
                        if !scratch.is_empty() {
                            self.scan(&scratch, delta);
                        }
                        self.tool_scratch = scratch;
                    }
                }
            }
        }
    }

    /// Parses ChatML (`<|im_end|>`, optional `<think>` / `<tool_call>`) token streams.
    fn push_chatml(&mut self, q: ChatMlSpecial, vocab: &Vocab, ids: &[u32], delta: &mut Delta) {
        for &id in ids {
            if q.think_start == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Thinking;
            } else if q.think_end == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if q.tool_call_start == Some(id) && self.state != State::Thinking {
                self.end_tool(vocab, delta);
                self.state = State::Tool;
                self.tool_name.clear();
            } else if (q.tool_call_end == Some(id) && self.state != State::Thinking)
                || id == q.im_end
                || q.endoftext == Some(id)
            {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if vocab.is_special(id) {
                // Other special markers carry no text.
            } else {
                match self.state {
                    State::Header | State::Text => {
                        self.content.push_into(vocab, id, &mut delta.content);
                    }
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => {
                        self.tool.push(id);
                    }
                }
            }
        }
    }

    /// Parses Mistral 5 Tekken v15 token streams (`[THINK]`/`[/THINK]`,
    /// `[TOOL_CALLS]name[ARGS]{...}`, optional `[CALL_ID]`, and `</s>`).
    fn push_mistral5(&mut self, m: Mistral5Special, vocab: &Vocab, ids: &[u32], delta: &mut Delta) {
        for &id in ids {
            if id == m.think_start {
                self.end_tool(vocab, delta);
                self.state = State::Thinking;
                self.mistral_in_call_id = false;
            } else if id == m.think_end {
                self.end_tool(vocab, delta);
                self.state = State::Text;
                self.mistral_in_call_id = false;
            } else if id == m.tool_calls && self.state != State::Thinking {
                self.end_tool(vocab, delta);
                self.state = State::Header;
                self.header.clear();
                self.mistral_in_call_id = false;
            } else if id == m.call_id && self.state == State::Header {
                self.mistral_in_call_id = true;
            } else if id == m.args && self.state == State::Header {
                let name = vocab.decode(&self.header).trim().to_owned();
                self.header.clear();
                self.mistral_in_call_id = false;
                self.state = State::Tool;
                self.tool.clear();
                self.tool_text = Detokenizer::default();
                self.call_name.clone_from(&name);
                self.call_arguments.clear();
                self.scan = Scan::Args {
                    depth: 0,
                    string: false,
                    escape: false,
                };
                delta.tool_part(ToolPart::Start(name));
            } else if id == m.eos {
                self.end_tool(vocab, delta);
                self.state = State::Text;
                self.mistral_in_call_id = false;
            } else if vocab.is_special(id) {
                // Other control markers carry no visible text.
            } else {
                match self.state {
                    State::Header => {
                        if !self.mistral_in_call_id {
                            self.header.push(id);
                        }
                    }
                    State::Text => self.content.push_into(vocab, id, &mut delta.content),
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => {
                        self.tool.push(id);
                        if self.forced_tool.is_none() {
                            let mut scratch = std::mem::take(&mut self.tool_scratch);
                            scratch.clear();
                            self.tool_text.push_into(vocab, id, &mut scratch);
                            if !scratch.is_empty() {
                                self.scan(&scratch, delta);
                            }
                            self.tool_scratch = scratch;
                        }
                    }
                }
            }
        }
    }

    /// Parses Meta Muse Glimmer 1.5 recipient-routed token streams
    /// (`<|start|>assistant to={self|user|commentary|tool}<|message|>...<|eom|>/<|eot|>`).
    fn push_muse_glimmer(
        &mut self,
        m: MuseGlimmerSpecial,
        vocab: &Vocab,
        ids: &[u32],
        delta: &mut Delta,
    ) {
        for &id in ids {
            if id == m.start {
                self.end_tool(vocab, delta);
                self.state = State::Header;
                self.header.clear();
            } else if id == m.message {
                self.end_tool(vocab, delta);
                let hdr = vocab.decode(&self.header);
                self.header.clear();
                let trimmed = hdr.trim();
                let recipient = trimmed
                    .rsplit_once("to=")
                    .map_or(trimmed, |(_, r)| r)
                    .trim();
                if recipient.eq_ignore_ascii_case("self") {
                    self.state = State::Thinking;
                } else if recipient.is_empty()
                    || recipient.eq_ignore_ascii_case("user")
                    || recipient.eq_ignore_ascii_case("commentary")
                    || recipient.eq_ignore_ascii_case("assistant")
                {
                    self.state = State::Text;
                } else {
                    self.state = State::Tool;
                    self.tool.clear();
                    self.tool_name = vocab.encode(recipient);
                }
            } else if id == m.eom || id == m.eot || m.end_of_text == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if vocab.is_special(id) {
                // Other control markers carry no visible text.
            } else {
                match self.state {
                    State::Header => self.header.push(id),
                    State::Text => self.content.push_into(vocab, id, &mut delta.content),
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => self.tool.push(id),
                }
            }
        }
    }

    /// Parses DeepSeek V2/V3/R1/V4.1 token streams (`<think>`/`</think>`, `<｜end▁of▁sentence｜>`,
    /// classic `<｜tool▁calls▁begin｜>` blocks, and V3.2/V4.1 `<｜DSML｜function_calls>` /
    /// `<dsml:function_calls>` tool-call blocks).
    fn push_deepseek(&mut self, d: DeepSeekSpecial, vocab: &Vocab, ids: &[u32], delta: &mut Delta) {
        let has_dsml = d.dsml_marker.is_some() || d.dsml_open.is_some();
        for &id in ids {
            // If we held a `<` token in `State::Text`, check whether the next token is `｜DSML｜`.
            if let Some(lt_id) = self.deepseek_pending_lt.take() {
                if d.dsml_marker == Some(id) {
                    self.state = State::Tool;
                    self.tool.clear();
                    self.deepseek_tool_buf.clear();
                    self.tool.push(lt_id);
                    self.tool.push(id);
                    self.deepseek_tool_buf.push_str(&vocab.decode(&[lt_id, id]));
                    continue;
                }
                self.content.push_into(vocab, lt_id, &mut delta.content);
            }

            if d.think_start == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Thinking;
            } else if d.think_end == Some(id) || id == d.eos {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if (d.tool_calls_begin == Some(id) || d.tool_call_begin == Some(id))
                && self.state != State::Thinking
            {
                self.end_tool(vocab, delta);
                self.state = State::Tool;
                self.tool.clear();
                self.deepseek_tool_buf.clear();
            } else if (d.tool_call_end == Some(id) || d.tool_calls_end == Some(id))
                && self.state != State::Thinking
            {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if id == d.user
                || id == d.assistant
                || d.bos == Some(id)
                || d.tool_outputs_begin == Some(id)
                || d.tool_outputs_end == Some(id)
                || d.tool_output_begin == Some(id)
                || d.tool_output_end == Some(id)
                || vocab.is_special(id)
            {
                // Control markers carry no visible text.
            } else {
                match self.state {
                    State::Header | State::Text => {
                        if d.dsml_open == Some(id) || d.dsml_marker == Some(id) {
                            self.state = State::Tool;
                            self.tool.clear();
                            self.deepseek_tool_buf.clear();
                            self.tool.push(id);
                            self.deepseek_tool_buf.push_str(&vocab.decode(&[id]));
                        } else if d.dsml_marker.is_some() && vocab.decode(&[id]) == "<" {
                            self.deepseek_pending_lt = Some(id);
                        } else {
                            self.content.push_into(vocab, id, &mut delta.content);
                        }
                    }
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => {
                        self.tool.push(id);
                        if has_dsml {
                            self.deepseek_tool_buf.push_str(&vocab.decode(&[id]));
                            if self
                                .deepseek_tool_buf
                                .ends_with("</｜DSML｜function_calls>")
                                || self.deepseek_tool_buf.ends_with("</dsml:function_calls>")
                            {
                                self.end_tool(vocab, delta);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Parses simple turn/EOS-delimited token streams (Llama 3, Gemma, Generic)
    /// with optional `<think>` / `</think>` markers.
    #[expect(
        clippy::too_many_arguments,
        reason = "flat optional special token IDs avoid a temporary wrapper struct"
    )]
    fn push_simple(
        &mut self,
        end_turn: u32,
        alt_eos: Option<u32>,
        think_start: Option<u32>,
        think_end: Option<u32>,
        vocab: &Vocab,
        ids: &[u32],
        delta: &mut Delta,
    ) {
        for &id in ids {
            if think_start == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Thinking;
            } else if think_end == Some(id) || id == end_turn || alt_eos == Some(id) {
                self.end_tool(vocab, delta);
                self.state = State::Text;
            } else if vocab.is_special(id) {
                // Header / control markers carry no text.
            } else {
                match self.state {
                    State::Header | State::Text => {
                        self.content.push_into(vocab, id, &mut delta.content);
                    }
                    State::Thinking => {
                        self.reasoning_tokens += 1;
                        self.reasoning.push_into(vocab, id, &mut delta.reasoning);
                    }
                    State::Tool => {
                        self.tool.push(id);
                    }
                }
            }
        }
    }

    /// Ends the generation: flushes held-back bytes and an unclosed tool call.
    pub fn finish(&mut self, vocab: &Vocab) -> Delta {
        let mut delta = Delta::default();
        self.finish_into(vocab, &mut delta);
        delta
    }

    /// Ends the generation, appending held-back bytes and an unclosed tool call to `delta`.
    pub fn finish_into(&mut self, vocab: &Vocab, delta: &mut Delta) {
        if let Some(lt_id) = self.deepseek_pending_lt.take() {
            self.content.push_into(vocab, lt_id, &mut delta.content);
        }
        self.end_tool(vocab, delta);
        self.content.flush_into(vocab, &mut delta.content);
        self.reasoning.flush_into(vocab, &mut delta.reasoning);
    }

    /// Reads `text`, the next of an open tool block's payload: opens the call once its
    /// payload reaches its argument object, then streams the object.
    fn scan(&mut self, text: &str, delta: &mut Delta) {
        let owned_tail: String;
        let text = if self.scan == Scan::Head {
            self.tool_head.push_str(text);
            match call_head(&self.tool_head) {
                Head::More => return,
                Head::Not => {
                    self.scan = Scan::Whole;
                    return;
                }
                Head::Call(name, at) => {
                    delta.tool_part(ToolPart::Start(name.clone()));
                    self.call_name = name;
                    owned_tail = self.tool_head.split_off(at);
                    self.scan = Scan::Args {
                        depth: 0,
                        string: false,
                        escape: false,
                    };
                    owned_tail.as_str()
                }
            }
        } else {
            text
        };
        let Scan::Args {
            mut depth,
            mut string,
            mut escape,
        } = self.scan
        else {
            return;
        };
        let mut end = text.len();
        let mut closed = false;
        for (i, c) in text.char_indices() {
            if string {
                if escape {
                    escape = false;
                } else if c == '\\' {
                    escape = true;
                } else if c == '"' {
                    string = false;
                }
                continue;
            }
            match c {
                '"' => string = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = i + c.len_utf8();
                        closed = true;
                        break;
                    }
                }
                _ => {}
            }
        }
        self.scan = if closed {
            Scan::Tail
        } else {
            Scan::Args {
                depth,
                string,
                escape,
            }
        };
        let piece = &text[..end];
        if !piece.is_empty() {
            self.call_arguments.push_str(piece);
            delta.tool_part(ToolPart::Arguments(piece.to_owned()));
        }
    }

    /// Closes a tool block, if one is open. A call that streamed ends with the arguments it
    /// streamed. Otherwise the payload is parsed whole: a call when it is a JSON object with
    /// an `args` object, else its text as content.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches Inkling, DeepSeek DSML/classic, Muse Glimmer ATEM, Qwen4 XML, and JSON tool parsing"
    )]
    fn end_tool(&mut self, vocab: &Vocab, delta: &mut Delta) {
        if self.state != State::Tool {
            return;
        }
        self.state = State::Text;
        let rest = self.tool_text.flush(vocab);
        if !rest.is_empty() {
            self.scan(&rest, delta);
        }
        let ids = std::mem::take(&mut self.tool);
        let scan = std::mem::replace(&mut self.scan, Scan::Head);
        self.tool_text = Detokenizer::default();
        self.tool_head.clear();
        self.deepseek_tool_buf.clear();
        if matches!(scan, Scan::Args { .. } | Scan::Tail) {
            delta.tool_part(ToolPart::End);
            delta.tool_calls.push(ToolCall {
                name: std::mem::take(&mut self.call_name),
                arguments: std::mem::take(&mut self.call_arguments),
            });
            return;
        }
        let raw = vocab.decode(&ids);
        let header = vocab.decode(&self.tool_name);
        let forced = self.forced_tool.take();
        let xml_protocol = matches!(
            self.protocol,
            ChatProtocol::ChatMl(ChatMlSpecial {
                xml_tool_calls: true,
                ..
            })
        );

        // DeepSeek-V4.1 DSML and V3/R1 classic tool calls.
        let deepseek_protocol = matches!(self.protocol, ChatProtocol::DeepSeek(_));
        if deepseek_protocol
            || raw.contains("｜DSML｜invoke")
            || raw.contains("<dsml:invoke")
            || raw.contains("<｜tool▁sep｜>")
        {
            let fallback_name = forced
                .as_deref()
                .or_else(|| (!header.trim().is_empty()).then_some(header.trim()));
            let dsml_calls = parse_dsml_tool_calls(&raw, fallback_name);
            if !dsml_calls.is_empty() {
                emit_tool_calls(dsml_calls, delta);
                return;
            }
            if let Some(classic) = parse_deepseek_classic_tool_call(&raw, fallback_name) {
                emit_tool_calls(vec![classic], delta);
                return;
            }
        }

        // Meta Muse Glimmer 1.5 ATEM tool calls (`<atem:function_calls><atem:invoke name="...">...`).
        let atem_protocol = matches!(self.protocol, ChatProtocol::MuseGlimmer(_));
        if atem_protocol || raw.contains("<atem:invoke") || raw.contains("<atem:parameter") {
            let fallback_name = forced
                .as_deref()
                .or_else(|| (!header.trim().is_empty()).then_some(header.trim()));
            let calls = parse_atem_tool_calls(&raw, fallback_name);
            if !calls.is_empty() {
                emit_tool_calls(calls, delta);
                return;
            }
        }

        // Forced named tool call reconstruction on non-Inkling protocols.
        if let Some(name) = forced {
            if xml_protocol {
                let prefixed = if raw.trim_start().starts_with("<function=") {
                    raw.clone()
                } else {
                    format!("<function={name}>\n{raw}")
                };
                let calls = parse_xml_tool_calls(&prefixed);
                if !calls.is_empty() {
                    emit_tool_calls(calls, delta);
                    return;
                }
            } else {
                let quoted = serde_json::to_string(&name).expect("string JSON encodes");
                let candidate = format!("{{\"name\":{quoted},\"arguments\":{raw}");
                let parsed = serde_json::from_str::<Value>(&candidate).or_else(|_| {
                    let closed = format!("{candidate}}}");
                    serde_json::from_str::<Value>(&closed)
                });
                if let Ok(Value::Object(mut payload)) = parsed {
                    let arguments = extract_json_arguments(&mut payload);
                    emit_tool_calls(vec![ToolCall { name, arguments }], delta);
                    return;
                }
            }
        }

        // Qwen 4 / Qwen3-Coder XML tool call blocks (`<function=name><parameter=k>v</parameter></function>`).
        if raw.contains("<function=") {
            let calls = parse_xml_tool_calls(&raw);
            if !calls.is_empty() {
                emit_tool_calls(calls, delta);
                return;
            }
        }

        match serde_json::from_str::<Value>(&raw) {
            Ok(Value::Object(mut payload)) => {
                let name = match payload.remove("name") {
                    Some(Value::String(name)) => name,
                    _ => header,
                };
                let arguments = extract_json_arguments(&mut payload);
                emit_tool_calls(vec![ToolCall { name, arguments }], delta);
            }
            _ => delta.content += &raw,
        }
    }
}

fn emit_tool_calls(calls: Vec<ToolCall>, delta: &mut Delta) {
    for call in calls {
        delta.tool_part(ToolPart::Start(call.name.clone()));
        delta.tool_part(ToolPart::Arguments(call.arguments.clone()));
        delta.tool_part(ToolPart::End);
        delta.tool_calls.push(call);
    }
}

fn extract_json_arguments(payload: &mut serde_json::Map<String, Value>) -> String {
    match payload
        .remove("args")
        .or_else(|| payload.remove("arguments"))
    {
        Some(args @ Value::Object(_)) => args.to_string(),
        Some(Value::String(s)) => s,
        _ => "{}".to_owned(),
    }
}

/// Parses DeepSeek-V3.2 / V4.1 DSML tool calls:
/// `<｜DSML｜function_calls><｜DSML｜invoke name="fn"><｜DSML｜parameter name="k" string="true">v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>`
/// (and `<dsml:invoke ...><dsml:parameter ...>...</dsml:parameter></dsml:invoke>`).
fn parse_dsml_tool_calls(raw: &str, fallback_name: Option<&str>) -> Vec<ToolCall> {
    let normalized = raw
        .replace("<｜DSML｜", "<dsml:")
        .replace("</｜DSML｜", "</dsml:")
        .replace("｜DSML｜invoke", "<dsml:invoke")
        .replace("｜DSML｜parameter", "<dsml:parameter");
    let unescape_attr = |s: &str| {
        s.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
    };
    let parse_params = |body: &str| -> String {
        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(ps) = cursor.find("<dsml:parameter") {
            let after_tag = &cursor[ps + "<dsml:parameter".len()..];
            let Some(gt) = after_tag.find('>') else {
                break;
            };
            let attr_part = &after_tag[..gt];
            let pname = attr_part
                .split("name=\"")
                .nth(1)
                .and_then(|s| s.split('"').next())
                .map(unescape_attr)
                .unwrap_or_default();
            let force_string = attr_part
                .split("string=\"")
                .nth(1)
                .and_then(|s| s.split('"').next())
                .is_some_and(|v| v.eq_ignore_ascii_case("true"));
            let val_rest = &after_tag[gt + 1..];
            let (raw_val, next) = match val_rest.find("</dsml:parameter>") {
                Some(end) => (
                    &val_rest[..end],
                    &val_rest[end + "</dsml:parameter>".len()..],
                ),
                None => (val_rest, ""),
            };
            if !pname.is_empty() {
                let val = if force_string {
                    Value::String(raw_val.to_owned())
                } else {
                    let trimmed = raw_val.trim();
                    serde_json::from_str::<Value>(trimmed)
                        .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
                };
                args.insert(pname, val);
            }
            cursor = next;
        }
        Value::Object(args).to_string()
    };

    let mut calls = Vec::new();
    let mut rest = normalized.as_str();
    while let Some(inv) = rest.find("<dsml:invoke") {
        let after_tag = &rest[inv + "<dsml:invoke".len()..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let attr_part = &after_tag[..gt];
        let name = attr_part
            .split("name=\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .map(unescape_attr)
            .filter(|s| !s.is_empty())
            .or_else(|| fallback_name.map(str::to_owned))
            .unwrap_or_default();
        let body_rest = &after_tag[gt + 1..];
        let (body, next) = match body_rest.find("</dsml:invoke>") {
            Some(end) => (
                &body_rest[..end],
                &body_rest[end + "</dsml:invoke>".len()..],
            ),
            None => (body_rest, ""),
        };
        if !name.is_empty() {
            calls.push(ToolCall {
                name,
                arguments: parse_params(body),
            });
        }
        rest = next;
    }
    if calls.is_empty()
        && (normalized.contains("<dsml:parameter") || normalized.contains("</dsml:invoke>"))
        && let Some(name) = fallback_name
    {
        calls.push(ToolCall {
            name: name.to_owned(),
            arguments: parse_params(&normalized),
        });
    }
    calls
}

/// Parses a DeepSeek V3/R1 classic tool call body (`function<｜tool▁sep｜>NAME\n```json\n{...}\n````).
fn parse_deepseek_classic_tool_call(raw: &str, fallback_name: Option<&str>) -> Option<ToolCall> {
    let (_, after_sep) = raw.split_once("<｜tool▁sep｜>")?;
    let trimmed = after_sep.trim();
    let (name_line, rest) = match trimmed.split_once('\n') {
        Some((n, r)) => (n.trim(), r.trim()),
        None => (trimmed, "{}"),
    };
    let name = if name_line.is_empty() {
        fallback_name?.to_owned()
    } else {
        name_line.to_owned()
    };
    let json_text = rest
        .strip_prefix("```json")
        .or_else(|| rest.strip_prefix("```"))
        .map(str::trim)
        .and_then(|s| s.strip_suffix("```"))
        .map_or(rest, str::trim);
    let arguments = match serde_json::from_str::<Value>(json_text) {
        Ok(Value::Object(map)) => Value::Object(map).to_string(),
        _ if json_text.is_empty() => "{}".to_owned(),
        _ => return None,
    };
    Some(ToolCall { name, arguments })
}

/// Parses Meta Muse Glimmer 1.5 ATEM tool calls:
/// `<atem:invoke name="fn"><atem:parameter name="k">v</atem:parameter></atem:invoke>`.
fn parse_atem_tool_calls(raw: &str, fallback_name: Option<&str>) -> Vec<ToolCall> {
    let unescape_attr = |s: &str| {
        s.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
    };
    let parse_params = |body: &str| -> String {
        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(ps) = cursor.find("<atem:parameter") {
            let after_tag = &cursor[ps + "<atem:parameter".len()..];
            let Some(gt) = after_tag.find('>') else {
                break;
            };
            let attr_part = &after_tag[..gt];
            let pname = attr_part
                .split("name=\"")
                .nth(1)
                .and_then(|s| s.split('"').next())
                .map(unescape_attr)
                .unwrap_or_default();
            let val_rest = &after_tag[gt + 1..];
            let (raw_val, next) = match val_rest.find("</atem:parameter>") {
                Some(end) => (
                    &val_rest[..end],
                    &val_rest[end + "</atem:parameter>".len()..],
                ),
                None => (val_rest, ""),
            };
            if !pname.is_empty() {
                let trimmed = raw_val.trim();
                let val = if (trimmed.starts_with('{') && trimmed.ends_with('}'))
                    || (trimmed.starts_with('[') && trimmed.ends_with(']'))
                    || matches!(trimmed, "true" | "false" | "null")
                {
                    serde_json::from_str::<Value>(trimmed)
                        .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
                } else if let Ok(n) = trimmed.parse::<i64>() {
                    Value::Number(n.into())
                } else if let Ok(f) = trimmed.parse::<f64>()
                    && let Some(n) = serde_json::Number::from_f64(f)
                {
                    Value::Number(n)
                } else {
                    Value::String(raw_val.to_owned())
                };
                args.insert(pname, val);
            }
            cursor = next;
        }
        Value::Object(args).to_string()
    };

    let mut calls = Vec::new();
    let mut rest = raw;
    while let Some(inv) = rest.find("<atem:invoke") {
        let after_tag = &rest[inv + "<atem:invoke".len()..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let attr_part = &after_tag[..gt];
        let name = attr_part
            .split("name=\"")
            .nth(1)
            .and_then(|s| s.split('"').next())
            .map(unescape_attr)
            .filter(|s| !s.is_empty())
            .or_else(|| fallback_name.map(str::to_owned))
            .unwrap_or_default();
        let body_rest = &after_tag[gt + 1..];
        let (body, next) = match body_rest.find("</atem:invoke>") {
            Some(end) => (
                &body_rest[..end],
                &body_rest[end + "</atem:invoke>".len()..],
            ),
            None => (body_rest, ""),
        };
        if !name.is_empty() {
            calls.push(ToolCall {
                name,
                arguments: parse_params(body),
            });
        }
        rest = next;
    }
    if calls.is_empty()
        && (raw.contains("<atem:parameter") || raw.contains("</atem:invoke>"))
        && let Some(name) = fallback_name
    {
        calls.push(ToolCall {
            name: name.to_owned(),
            arguments: parse_params(raw),
        });
    }
    calls
}

/// Parses Qwen 4 XML tool call bodies (`<function=name>\n<parameter=k>\nv\n</parameter>\n</function>`).
fn parse_xml_tool_calls(raw: &str) -> Vec<ToolCall> {
    let normalized = raw.replace("\r\n", "\n");
    let mut calls = Vec::new();
    let mut rest = normalized.as_str();
    while let Some(fn_start) = rest.find("<function=") {
        let after_open = &rest[fn_start + "<function=".len()..];
        let Some(gt) = after_open.find('>') else {
            break;
        };
        let name = after_open[..gt].trim();
        let after_header = &after_open[gt + 1..];
        let (body, next_rest) = if let Some(fn_end) = after_header.find("</function>") {
            (
                &after_header[..fn_end],
                &after_header[fn_end + "</function>".len()..],
            )
        } else {
            (after_header, "")
        };
        if !name.is_empty() {
            let mut args = serde_json::Map::new();
            let mut p_rest = body;
            while let Some(p_start) = p_rest.find("<parameter=") {
                let after_p = &p_rest[p_start + "<parameter=".len()..];
                let Some(p_gt) = after_p.find('>') else {
                    break;
                };
                let key = after_p[..p_gt].trim();
                let mut val_area = &after_p[p_gt + 1..];
                if let Some(stripped) = val_area.strip_prefix('\n') {
                    val_area = stripped;
                }
                let Some(p_end) = val_area.find("</parameter>") else {
                    break;
                };
                let val_raw = val_area[..p_end]
                    .strip_suffix('\n')
                    .unwrap_or(&val_area[..p_end]);
                if !key.is_empty() {
                    let trimmed = val_raw.trim();
                    let parsed_val = match trimmed {
                        "True" => Value::Bool(true),
                        "False" => Value::Bool(false),
                        "None" => Value::Null,
                        _ => serde_json::from_str::<Value>(val_raw)
                            .unwrap_or_else(|_| Value::String(val_raw.to_owned())),
                    };
                    args.insert(key.to_owned(), parsed_val);
                }
                p_rest = &val_area[p_end + "</parameter>".len()..];
            }
            calls.push(ToolCall {
                name: name.to_owned(),
                arguments: Value::Object(args).to_string(),
            });
        }
        rest = next_rest;
    }
    calls
}

/// What the start of a tool payload says.
#[derive(Debug, PartialEq, Eq)]
enum Head {
    /// It can still open a call.
    More,
    /// It cannot.
    Not,
    /// It opens a call of this name, whose argument object starts at this byte.
    Call(String, usize),
}

/// Reads the start of a tool payload as `{"name":"<name>","args":{`, with any JSON
/// whitespace between the tokens.
fn call_head(text: &str) -> Head {
    match read_head(text) {
        Ok(at) => at,
        Err(head) => head,
    }
}

/// [`call_head`], with [`Head::More`] and [`Head::Not`] as errors.
fn read_head(text: &str) -> Result<Head, Head> {
    fn literal(rest: &mut &str, literal: &str) -> Result<(), Head> {
        *rest = rest.trim_start_matches([' ', '\t', '\n', '\r']);
        if let Some(after) = rest.strip_prefix(literal) {
            *rest = after;
            Ok(())
        } else if literal.starts_with(*rest) {
            Err(Head::More)
        } else {
            Err(Head::Not)
        }
    }
    let mut rest = text;
    for token in ["{", "\"name\"", ":", "\""] {
        literal(&mut rest, token)?;
    }
    let mut escape = false;
    let close = rest
        .char_indices()
        .find_map(|(i, c)| {
            let close = !escape && c == '"';
            escape = !escape && c == '\\';
            close.then_some(i)
        })
        .ok_or(Head::More)?;
    let name = serde_json::from_str::<String>(&text[text.len() - rest.len() - 1..][..close + 2])
        .map_err(|_| Head::Not)?;
    rest = &rest[close + 1..];
    for token in [",", "\"args\"", ":", "{"] {
        literal(&mut rest, token)?;
    }
    Ok(Head::Call(name, text.len() - rest.len() - 1))
}

/// Turns ids into text a few at a time, special tokens included, holding back ids that end
/// inside a UTF-8 character.
///
/// For byte-level tokenizers, uses `Vocab::byte_token` for O(1) table lookup and
/// incremental UTF-8 streaming with zero per-token tokenizer calls. For other decoders,
/// keeps a bounded one-step context window as text-generation-inference does.
#[derive(Clone, Default)]
pub struct Detokenizer {
    /// Held incomplete/trailing UTF-8 bytes on the O(1) byte-level path.
    pending: Vec<u8>,
    /// Bounded token window for non-byte-level fallback decoders.
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
    /// Cached byte length of `vocab.decode(&ids[prefix..read])` on the fallback path.
    before_len: Option<usize>,
}

impl Detokenizer {
    pub fn push(&mut self, vocab: &Vocab, id: u32) -> String {
        let mut out = String::new();
        self.push_into(vocab, id, &mut out);
        out
    }

    /// Decodes `id` and appends any newly completed UTF-8 text directly into `out`.
    pub fn push_into(&mut self, vocab: &Vocab, id: u32, out: &mut String) {
        if let Some(bytes) = vocab.byte_token(id) {
            if bytes.is_empty() {
                return;
            }
            if self.pending.is_empty()
                && let Ok(valid) = std::str::from_utf8(bytes)
            {
                out.push_str(valid);
                return;
            }
            self.pending.extend_from_slice(bytes);
            flush_valid_utf8(&mut self.pending, out);
            return;
        }
        self.ids.push(id);
        let before_len = if self.prefix == self.read {
            0
        } else if let Some(len) = self.before_len {
            len
        } else {
            let len = vocab.decode(&self.ids[self.prefix..self.read]).len();
            self.before_len = Some(len);
            len
        };
        let after = vocab.decode(&self.ids[self.prefix..]);
        if after.len() > before_len
            && !after.ends_with('\u{fffd}')
            && let Some(new) = after.get(before_len..)
        {
            out.push_str(new);
            let old_read = self.read;
            let len = self.ids.len();
            if old_read > 0 {
                let keep = len - old_read;
                self.ids.copy_within(old_read.., 0);
                self.ids.truncate(keep);
                self.prefix = 0;
                self.read = keep;
            } else {
                self.prefix = old_read;
                self.read = len;
            }
            self.before_len = None;
        }
    }

    pub fn flush(&mut self, vocab: &Vocab) -> String {
        let mut out = String::new();
        self.flush_into(vocab, &mut out);
        out
    }

    /// Flushes any held-back bytes directly into `out`.
    pub fn flush_into(&mut self, vocab: &Vocab, out: &mut String) {
        if !self.pending.is_empty() {
            for chunk in self.pending.utf8_chunks() {
                out.push_str(chunk.valid());
                if !chunk.invalid().is_empty() {
                    out.push('\u{fffd}');
                }
            }
            self.pending.clear();
            return;
        }
        if self.read == self.ids.len() {
            self.ids.clear();
            self.prefix = 0;
            self.read = 0;
            self.before_len = None;
            return;
        }
        let before_len = if self.prefix == self.read {
            0
        } else {
            self.before_len
                .unwrap_or_else(|| vocab.decode(&self.ids[self.prefix..self.read]).len())
        };
        let after = vocab.decode(&self.ids[self.prefix..]);
        if let Some(tail) = after.get(before_len..) {
            out.push_str(tail);
        }
        self.ids.clear();
        self.prefix = 0;
        self.read = 0;
        self.before_len = None;
    }
}

/// Emits every completed UTF-8 chunk from `pending` into `out`, holding back only a
/// trailing incomplete UTF-8 sequence (or trailing invalid byte) so no `\u{fffd}` leaks
/// across token boundaries.
fn flush_valid_utf8(pending: &mut Vec<u8>, out: &mut String) {
    let total = pending.len();
    let mut consumed = 0;
    for chunk in pending.utf8_chunks() {
        let valid = chunk.valid();
        if !valid.is_empty() {
            out.push_str(valid);
            consumed += valid.len();
        }
        let invalid = chunk.invalid();
        if invalid.is_empty() {
            break;
        }
        if consumed + invalid.len() < total {
            // Followed by more bytes: definitely invalid rather than an incomplete suffix.
            out.push('\u{fffd}');
            consumed += invalid.len();
        } else {
            break;
        }
    }
    if consumed == total {
        pending.clear();
    } else if consumed > 0 {
        let rem = total - consumed;
        pending.copy_within(consumed.., 0);
        pending.truncate(rem);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::chat::tests::{synthetic_vocab, vocab};

    #[test]
    fn detokenizer_handles_split_utf8_and_invalid_bytes() {
        let vocab = synthetic_vocab();
        let mut detok = Detokenizer::default();
        let mut out = String::new();
        // Feed "a🦀世界b" one raw byte token at a time.
        let bytes = "a🦀世界b".as_bytes();
        for &b in bytes {
            let piece = detok.push(&vocab, u32::from(b));
            assert!(!piece.contains('\u{fffd}'), "split char leaked: {piece:?}");
            out.push_str(&piece);
        }
        out.push_str(&detok.flush(&vocab));
        assert_eq!(out, "a🦀世界b");

        // Invalid byte followed by ASCII emits replacement once followed by valid bytes;
        // trailing invalid byte is held until flush.
        let mut detok = Detokenizer::default();
        assert_eq!(detok.push(&vocab, 0xFF), "");
        assert_eq!(detok.push(&vocab, u32::from(b'x')), "\u{fffd}x");
        assert_eq!(detok.push(&vocab, 0xFE), "");
        assert_eq!(detok.flush(&vocab), "\u{fffd}");
    }

    #[test]
    fn parser_streams_synthetic_thinking_text_and_tool_call() {
        let vocab = synthetic_vocab();
        let s = vocab.special;
        let mut ids = vec![s.content_thinking];
        ids.extend(vocab.encode("Plan."));
        ids.extend([s.end_message, s.message_model, s.content_text]);
        ids.extend(vocab.encode("Hi 🦀!"));
        ids.extend([s.end_message, s.message_model]);
        ids.extend(vocab.encode("get_weather"));
        ids.push(s.content_invoke_tool_json);
        ids.extend(vocab.encode(r#"{"name":"get_weather","args":{"city":"Paris"}}"#));
        ids.extend([s.end_message, s.content_model_end_sampling]);

        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut all = Delta::default();
        for &id in &ids {
            parser.push_into(&vocab, &[id], &mut all);
            assert!(!all.content.contains('\u{fffd}'));
        }
        parser.finish_into(&vocab, &mut all);
        assert_eq!(all.reasoning, "Plan.");
        assert_eq!(all.content, "Hi 🦀!");
        assert_eq!(
            all.tool_calls,
            [ToolCall {
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            }]
        );
    }

    #[test]
    fn benchmark_detokenizer_fast_vs_hf_window() {
        let vocab = synthetic_vocab();
        let sample = vocab.encode("Hello world the quick brown fox jumps over lazy dog 🦀 世界!\n");
        let n_tokens = 4_000usize;
        let stream: Vec<u32> = (0..n_tokens).map(|i| sample[i % sample.len()]).collect();

        // Simulate old double-HF-decode per token using `vocab.tokenizer.decode` via a
        // non-fast loop over a 2-token window.
        let t0 = std::time::Instant::now();
        let mut old_ids = Vec::new();
        let mut prefix = 0usize;
        let mut read = 0usize;
        let mut old_text = String::new();
        for &id in &stream {
            old_ids.push(id);
            let before = vocab.decode_hf(&old_ids[prefix..read]);
            let after = vocab.decode_hf(&old_ids[prefix..]);
            if after.len() > before.len()
                && !after.ends_with('\u{fffd}')
                && let Some(new) = after.get(before.len()..)
            {
                prefix = read;
                read = old_ids.len();
                old_text.push_str(new);
            }
        }
        let old_ns = t0.elapsed().as_secs_f64() * 1e9 / n_tokens as f64;

        let t1 = std::time::Instant::now();
        let mut detok = Detokenizer::default();
        let mut new_text = String::new();
        for &id in &stream {
            detok.push_into(&vocab, id, &mut new_text);
        }
        detok.flush_into(&vocab, &mut new_text);
        let new_ns = t1.elapsed().as_secs_f64() * 1e9 / n_tokens as f64;

        assert_eq!(new_text, old_text);
        eprintln!(
            "detokenizer ({n_tokens} toks): old_window={old_ns:.1} ns/tok, fast_byte_table={new_ns:.1} ns/tok ({:.1}x)",
            old_ns / new_ns.max(1e-9)
        );
    }

    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn parses_blocks_one_id_at_a_time() {
        let vocab = vocab();
        let s = vocab.special;
        let mut ids = vec![s.content_thinking];
        ids.extend(vocab.encode("Let me think."));
        ids.extend([s.end_message, s.message_model, s.content_text]);
        ids.extend(vocab.encode("Hello, 世界 🦀!"));
        ids.extend([s.end_message, s.message_model]);
        ids.extend(vocab.encode("get_weather"));
        ids.push(s.content_invoke_tool_json);
        ids.extend(vocab.encode(r#"{"name":"get_weather","args":{"city":"Paris"}}"#));
        ids.extend([s.end_message, s.content_model_end_sampling]);

        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        for &id in &ids {
            let delta = parser.push(&vocab, &[id]);
            assert!(
                !delta.content.contains('\u{fffd}'),
                "a split character leaked"
            );
            content += &delta.content;
            reasoning += &delta.reasoning;
            calls.extend(delta.tool_calls);
        }
        let rest = parser.finish(&vocab);
        assert!(rest.content.is_empty() && rest.reasoning.is_empty());
        assert_eq!(reasoning, "Let me think.");
        assert_eq!(content, "Hello, 世界 🦀!");
        assert_eq!(
            calls,
            [ToolCall {
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
            }]
        );
        assert_eq!(
            parser.reasoning_tokens(),
            vocab.encode("Let me think.").len()
        );
    }

    #[test]
    fn call_heads_open_at_the_argument_object() {
        let head = r#"{"name": "get_weather", "args": {"#;
        for end in 0..head.len() - 1 {
            assert_eq!(call_head(&head[..end]), Head::More, "{}", &head[..end]);
        }
        assert_eq!(
            call_head(head),
            Head::Call("get_weather".to_owned(), head.len() - 1)
        );
        assert_eq!(
            call_head(r#"{"name":"a\"b","args":{}}"#),
            Head::Call("a\"b".to_owned(), 22)
        );
        for not in [
            r#"{"args":{}"#,
            r#"{"name":"a","args":["#,
            "[",
            r#"{"name":1"#,
        ] {
            assert_eq!(call_head(not), Head::Not, "{not}");
        }
    }

    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn other_payloads_end_whole() {
        let vocab = vocab();
        let s = vocab.special;
        let run = |payload: &str| {
            let mut ids = vec![s.message_model];
            ids.extend(vocab.encode("f"));
            ids.push(s.content_invoke_tool_json);
            ids.extend(vocab.encode(payload));
            ids.push(s.end_message);
            let mut parser = Parser::new(&vocab, &Ending::Generate);
            let mut all = Delta::default();
            for &id in &ids {
                let delta = parser.push(&vocab, &[id]);
                all.content += &delta.content;
                all.tool_calls.extend(delta.tool_calls);
                for part in delta.tool_parts {
                    all.tool_part(part);
                }
            }
            all
        };
        // Arguments before the name: one call, its parts at its end.
        let all = run(r#"{"args":{"b":1,"a":2},"name":"g"}"#);
        let call = ToolCall {
            name: "g".to_owned(),
            arguments: r#"{"a":2,"b":1}"#.to_owned(),
        };
        assert_eq!(all.tool_calls, std::slice::from_ref(&call));
        assert_eq!(
            all.tool_parts,
            [
                ToolPart::Start(call.name),
                ToolPart::Arguments(call.arguments),
                ToolPart::End
            ]
        );
        // Not JSON: text.
        let all = run("no call");
        assert_eq!(all.content, "no call");
        assert!(all.tool_calls.is_empty() && all.tool_parts.is_empty());
        // Streamed arguments are kept as written, and text after them is dropped.
        let all = run(r#"{"name":"g","args":{ "a" : [1, "}"] } }"#);
        assert_eq!(all.tool_calls[0].arguments, r#"{ "a" : [1, "}"] }"#);
    }

    #[test]
    fn qwen4_chat_render_and_parse_roundtrip() {
        use serde_json::json;
        use tokenizers::Tokenizer;

        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 20, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 21, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 22, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 23, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 24, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 25, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 26, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 27, "content": "<tool_response>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 28, "content": "</tool_response>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "system": 1,
                    "user": 2,
                    "assistant": 3,
                    "Hello": 4,
                    "thinking": 5,
                    "answer": 6,
                    "Reasoning": 7,
                    "effort": 8,
                    "is": 9,
                    "set": 10,
                    "to": 11,
                    "high.": 12,
                    "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}": 13
                }
            }
        });
        let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let vocab = Vocab::from_tokenizer(tok).expect("load synthetic Qwen4 vocab");
        let ChatProtocol::ChatMl(q) = vocab.protocol else {
            panic!("expected ChatML protocol, got {:?}", vocab.protocol);
        };
        assert_eq!(vocab.stop_ids(), vec![q.im_end, q.endoftext.unwrap()]);

        let rendered = vocab
            .render_to(
                &[json!({"role": "user", "content": "Hello"})],
                &[],
                0.9,
                &Ending::Generate,
            )
            .expect("render Qwen4 prompt");
        assert_eq!(rendered.first().copied(), Some(q.im_start));
        assert_eq!(rendered.last().copied(), q.think_start);

        // Parse thinking -> answer -> tool_call -> im_end.
        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut seq = Vec::new();
        seq.extend(vocab.encode("thinking"));
        seq.push(q.think_end.unwrap());
        seq.extend(vocab.encode("answer"));
        seq.push(q.tool_call_start.unwrap());
        seq.extend(vocab.encode(r#"{"name":"get_weather","arguments":{"city":"Paris"}}"#));
        seq.push(q.tool_call_end.unwrap());
        seq.push(q.im_end);

        let mut delta = Delta::default();
        parser.push_into(&vocab, &seq, &mut delta);
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.reasoning, "thinking");
        assert_eq!(delta.content, "answer");
        assert_eq!(delta.tool_calls.len(), 1);
        assert_eq!(delta.tool_calls[0].name, "get_weather");
        assert_eq!(delta.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn plain_chatml_without_think_and_llama3_roundtrip() {
        use serde_json::json;
        use tokenizers::Tokenizer;

        // 1. Plain ChatML (e.g. Qwen 2.5 Instruct without <think> or <tool_call> tokens).
        let chatml_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 10, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 11, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 12, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "user": 1, "assistant": 2, "Hi": 3, "Hello": 4}
            }
        });
        let vocab = Vocab::from_tokenizer(
            Tokenizer::from_bytes(chatml_json.to_string().as_bytes()).unwrap(),
        )
        .expect("load plain ChatML vocab");
        let ChatProtocol::ChatMl(c) = vocab.protocol else {
            panic!("expected ChatML protocol");
        };
        assert!(c.think_start.is_none());
        let rendered = vocab
            .render_to(
                &[json!({"role": "user", "content": "Hi"})],
                &[],
                0.9,
                &Ending::Generate,
            )
            .expect("render plain ChatML prompt");
        assert_eq!(rendered.first().copied(), Some(c.im_start));
        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut seq = vocab.encode("Hello");
        seq.push(c.im_end);
        let mut delta = Delta::default();
        parser.push_into(&vocab, &seq, &mut delta);
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.reasoning, "");
        assert_eq!(delta.content, "Hello");

        // 2. Llama 3 Instruct protocol.
        let llama3_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 10, "content": "<|begin_of_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 11, "content": "<|end_of_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 12, "content": "<|start_header_id|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 13, "content": "<|end_header_id|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 14, "content": "<|eot_id|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "user": 1, "assistant": 2, "Hi": 3, "Hello": 4}
            }
        });
        let vocab = Vocab::from_tokenizer(
            Tokenizer::from_bytes(llama3_json.to_string().as_bytes()).unwrap(),
        )
        .expect("load Llama 3 vocab");
        let ChatProtocol::Llama3(l) = vocab.protocol else {
            panic!("expected Llama3 protocol");
        };
        assert_eq!(vocab.stop_ids(), vec![l.eot_id, l.end_of_text.unwrap()]);
        assert_eq!(vocab.end_turn_id(), l.eot_id);
        let rendered = vocab
            .render_to(
                &[json!({"role": "user", "content": "Hi"})],
                &[],
                0.9,
                &Ending::Generate,
            )
            .expect("render Llama 3 prompt");
        assert_eq!(rendered.first().copied(), Some(l.begin_of_text));
        assert_eq!(rendered.last().copied(), Some(l.end_header_id));
        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut seq = vocab.encode("Hello");
        seq.push(l.eot_id);
        let mut delta = Delta::default();
        parser.push_into(&vocab, &seq, &mut delta);
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.content, "Hello");
    }

    #[test]
    fn parses_qwen4_xml_tool_calls_with_typed_parameters() {
        let body = "\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n\
                    <parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n\
                    </function>\n";
        let calls = parse_xml_tool_calls(body);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].arguments).expect("valid json");
        assert_eq!(
            args,
            serde_json::json!({"city": "Tokyo", "days": 3, "metric": true})
        );
    }

    #[test]
    fn parses_qwen4_xml_forced_and_normal_tool_calls_in_parser() {
        let qwen4_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 100, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 101, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 102, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 103, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 104, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 105, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 106, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 107, "content": "<tts_pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0, "user": 1, "assistant": 2, "system": 3, "Hi": 4,
                    "<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n": 5,
                    "<parameter=city>\nOsaka\n</parameter>\n</function>\n": 6
                }
            }
        });
        let vocab = Vocab::from_tokenizer(
            tokenizers::Tokenizer::from_bytes(qwen4_json.to_string().as_bytes()).unwrap(),
        )
        .expect("load Qwen 4 vocab");
        let ChatProtocol::ChatMl(c) = vocab.protocol else {
            panic!("expected ChatML protocol");
        };
        assert!(c.xml_tool_calls);
        let tc_start = c.tool_call_start.expect("tool_call_start");
        let tc_end = c.tool_call_end.expect("tool_call_end");

        // Normal XML tool call inside <tool_call>...</tool_call>.
        let mut parser = Parser::new(&vocab, &Ending::Answer);
        let mut delta = Delta::default();
        parser.push_into(&vocab, &[tc_start, 5, tc_end, c.im_end], &mut delta);
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.tool_calls.len(), 1);
        assert_eq!(delta.tool_calls[0].name, "get_weather");
        assert_eq!(delta.tool_calls[0].arguments, r#"{"city":"Osaka"}"#);

        // Forced named XML tool call (prompt already prefilled `<function=get_weather>\n`).
        let mut forced = Parser::new(&vocab, &Ending::Call("get_weather"));
        let mut forced_delta = Delta::default();
        forced.push_into(&vocab, &[6, tc_end, c.im_end], &mut forced_delta);
        forced.finish_into(&vocab, &mut forced_delta);
        assert_eq!(forced_delta.tool_calls.len(), 1);
        assert_eq!(forced_delta.tool_calls[0].name, "get_weather");
        assert_eq!(forced_delta.tool_calls[0].arguments, r#"{"city":"Osaka"}"#);

        // Python-style True/False/None literals in XML parameters become JSON booleans/null.
        let calls = parse_xml_tool_calls(
            "<function=run_test>\n<parameter=flag>\nTrue\n</parameter>\n\
             <parameter=off>\nFalse\n</parameter>\n<parameter=opt>\nNone\n</parameter>\n\
             <parameter=n>\n5\n</parameter>\n</function>\n",
        );
        assert_eq!(calls.len(), 1);
        let parsed: Value = serde_json::from_str(&calls[0].arguments).expect("valid json");
        assert_eq!(parsed["flag"], Value::Bool(true));
        assert_eq!(parsed["off"], Value::Bool(false));
        assert_eq!(parsed["opt"], Value::Null);
        assert_eq!(parsed["n"], serde_json::json!(5));

        // Tool-call tags appearing inside an open <think> block must not terminate thinking.
        let mut think_parser = Parser::new(&vocab, &Ending::Generate);
        let mut think_delta = Delta::default();
        let think_end = c.think_end.expect("think_end");
        think_parser.push_into(
            &vocab,
            &[
                tc_start, 5, tc_end, think_end, tc_start, 5, tc_end, c.im_end,
            ],
            &mut think_delta,
        );
        think_parser.finish_into(&vocab, &mut think_delta);
        assert_eq!(think_delta.tool_calls.len(), 1);
        assert_eq!(think_delta.tool_calls[0].name, "get_weather");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Mistral 5 Tekken v15 render, streaming parallel tool-call, and forced-call test"
    )]
    fn mistral5_tekken_v15_renders_and_streams_tool_calls() {
        use siphon::TekkenTokenizer;

        // Build a minimal byte-level Tekken v15 tokenizer covering ASCII bytes 0..128.
        let mut vocab_entries = Vec::with_capacity(128);
        for b in 0u8..128 {
            // Simple base64 encoder for single bytes.
            const ALPH: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let b64 = format!(
                "{}{}==",
                ALPH[(b >> 2) as usize] as char,
                ALPH[((b & 0x03) << 4) as usize] as char
            );
            vocab_entries.push(serde_json::json!({"rank": u32::from(b), "token_bytes": b64}));
        }
        let tekken_json = serde_json::json!({
            "config": {
                "default_num_special_tokens": 50,
                "default_vocab_size": 178,
                "version": "v15"
            },
            "vocab": vocab_entries,
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
                {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
                {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
                {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
                {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
                {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
                {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
                {"rank": 32, "token_str": "[ARGS]", "is_control": true},
                {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false},
                {"rank": 35, "token_str": "[/THINK]", "is_control": false},
                {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
                {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
            ]
        });
        let tekken = TekkenTokenizer::from_json_str(&tekken_json.to_string()).expect("tekken");
        let vocab = Vocab::from_tekken(tekken);
        let ChatProtocol::Mistral5(m) = vocab.protocol else {
            panic!("expected Mistral5 protocol");
        };

        // 1. Prompt rendering follows official InstructTokenizerV15 ordering.
        let tools = [serde_json::json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "strict": true,
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        let messages = [
            serde_json::json!({"role": "system", "content": "Be concise."}),
            serde_json::json!({"role": "user", "content": "Check a.rs"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "reasoning_content": "Let me read it.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{\"path\":\"a.rs\"}"}
                }]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"}),
        ];
        let rendered = vocab
            .render_to(&messages, &tools, 0.8, &Ending::Generate)
            .expect("render mistral5");
        assert_eq!(rendered[0], m.bos);
        let pos = |tok: u32| rendered.iter().position(|&id| id == tok);
        assert!(pos(m.system_start) < pos(m.available_tools_start));
        assert!(pos(m.available_tools_end) < pos(m.model_settings_start));
        assert!(pos(m.model_settings_end) < pos(m.inst_start));
        assert!(pos(m.inst_end) < pos(m.think_start));
        assert!(pos(m.think_end) < pos(m.tool_calls));
        assert!(pos(m.tool_calls) < pos(m.args));
        assert!(pos(m.args) < pos(m.eos));
        assert!(pos(m.eos) < pos(m.tool_results_start));
        assert_eq!(rendered.last().copied(), Some(m.tool_results_end));
        // `function.strict` must be stripped from [AVAILABLE_TOOLS].
        let avail_start = pos(m.available_tools_start).unwrap() + 1;
        let avail_end = pos(m.available_tools_end).unwrap();
        let avail_str = vocab.decode(&rendered[avail_start..avail_end]);
        assert!(!avail_str.contains("\"strict\""));

        // 2. Streaming parser handles [THINK] + parallel [TOOL_CALLS]name[ARGS]{...}</s>.
        let mut seq = vec![m.think_start];
        seq.extend(vocab.encode("Need two tools."));
        seq.push(m.think_end);
        seq.push(m.tool_calls);
        seq.extend(vocab.encode("read"));
        seq.push(m.args);
        seq.extend(vocab.encode(r#"{"path":"a.rs"}"#));
        seq.push(m.tool_calls);
        seq.extend(vocab.encode("bash"));
        seq.push(m.args);
        seq.extend(vocab.encode(r#"{"command":"ls -la"}"#));
        seq.push(m.eos);

        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut delta = Delta::default();
        for &tok in &seq {
            parser.push_into(&vocab, &[tok], &mut delta);
        }
        parser.finish_into(&vocab, &mut delta);
        assert_eq!(delta.reasoning, "Need two tools.");
        assert_eq!(delta.content, "");
        assert_eq!(delta.tool_calls.len(), 2);
        assert_eq!(delta.tool_calls[0].name, "read");
        assert_eq!(delta.tool_calls[0].arguments, r#"{"path":"a.rs"}"#);
        assert_eq!(delta.tool_calls[1].name, "bash");
        assert_eq!(delta.tool_calls[1].arguments, r#"{"command":"ls -la"}"#);
        assert!(matches!(delta.tool_parts.first(), Some(ToolPart::Start(n)) if n == "read"));
        assert!(matches!(delta.tool_parts.last(), Some(ToolPart::End)));

        // 3. Forced Ending::Call("read") reconstructs tool call cleanly.
        let mut forced = Parser::new(&vocab, &Ending::Call("read"));
        let mut f_delta = Delta::default();
        let mut f_seq = vocab.encode(r#"{"path":"b.rs"}"#);
        f_seq.push(m.eos);
        forced.push_into(&vocab, &f_seq, &mut f_delta);
        forced.finish_into(&vocab, &mut f_delta);
        assert_eq!(f_delta.tool_calls.len(), 1);
        assert_eq!(f_delta.tool_calls[0].name, "read");
        assert_eq!(f_delta.tool_calls[0].arguments, r#"{"path":"b.rs"}"#);
    }

    #[test]
    fn muse_glimmer_atem_tool_call_and_recipient_parsing() {
        let raw = concat!(
            "<atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"metric\">true</atem:parameter>\n",
            "<atem:parameter name=\"tags\">[\"rain\",\"wind\"]</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls>"
        );
        let calls = parse_atem_tool_calls(raw, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).expect("valid json");
        assert_eq!(parsed["city"], "Tokyo");
        assert_eq!(parsed["days"], 3);
        assert_eq!(parsed["metric"], true);
        assert_eq!(parsed["tags"], serde_json::json!(["rain", "wind"]));

        // Forced zero-arg tool call (`Ending::Call("ping")` prefills `<atem:invoke name="ping">\n`).
        let zero_arg =
            parse_atem_tool_calls("</atem:invoke>\n</atem:function_calls>", Some("ping"));
        assert_eq!(zero_arg.len(), 1);
        assert_eq!(zero_arg[0].name, "ping");
        assert_eq!(zero_arg[0].arguments, "{}");
    }

    #[test]
    fn deepseek_v41_streaming_think_and_dsml_and_classic_tool_parsing() {
        use tokenizers::{
            AddedToken, Tokenizer,
            models::bpe::{BPE, Vocab as BpeVocab},
            pre_tokenizers::byte_level::ByteLevel,
        };

        let mut byte_vocab = BpeVocab::default();
        for b in 0u8..=255 {
            let s = match b {
                b'\n' => "\u{010A}".to_owned(),
                b' ' => "\u{0120}".to_owned(),
                33..=126 => (b as char).to_string(),
                _ => format!("__b{b}__"),
            };
            byte_vocab.insert(s, u32::from(b));
        }
        let bpe = BPE::builder()
            .vocab_and_merges(byte_vocab, vec![])
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        let bl = ByteLevel::default().add_prefix_space(false);
        tok.with_pre_tokenizer(Some(bl));
        tok.with_decoder(Some(bl));
        let _ = tok.add_special_tokens([
            AddedToken::from("<｜begin▁of▁sentence｜>", true),
            AddedToken::from("<｜end▁of▁sentence｜>", true),
        ]);
        let _ = tok.add_tokens([
            AddedToken::from("<｜User｜>", false),
            AddedToken::from("<｜Assistant｜>", false),
            AddedToken::from("<｜tool▁calls▁begin｜>", false),
            AddedToken::from("<｜tool▁calls▁end｜>", false),
            AddedToken::from("<｜tool▁call▁begin｜>", false),
            AddedToken::from("<｜tool▁call▁end｜>", false),
            AddedToken::from("<｜tool▁sep｜>", false),
            AddedToken::from("<think>", false),
            AddedToken::from("</think>", false),
            AddedToken::from("｜DSML｜", false),
        ]);

        let vocab = Vocab::from_tokenizer(tok).expect("load DeepSeek-V4.1 vocab");
        let ChatProtocol::DeepSeek(d) = vocab.protocol else {
            panic!("expected DeepSeek protocol");
        };

        // 1. Streamed `<think>...</think>` + plain `<` comparison (`a < b`) + DSML tool call.
        let mut seq = vocab.encode("Check directory first.");
        seq.push(d.think_end.unwrap());
        seq.extend(vocab.encode("Note: 1 < 2.\n"));
        seq.extend(vocab.encode("<"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("function_calls>\n<"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("invoke name=\"bash\">\n<"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("parameter name=\"cmd\" string=\"true\">123</"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("parameter>\n<"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("parameter name=\"timeout\" string=\"false\">30</"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("parameter>\n</"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("invoke>\n</"));
        seq.push(d.dsml_marker.unwrap());
        seq.extend(vocab.encode("function_calls>"));
        seq.push(d.eos);

        let mut parser = Parser::new(&vocab, &Ending::Generate);
        let mut delta = Delta::default();
        for &id in &seq {
            parser.push_into(&vocab, &[id], &mut delta);
        }
        parser.finish_into(&vocab, &mut delta);

        assert_eq!(delta.reasoning, "Check directory first.");
        assert_eq!(delta.content, "Note: 1 < 2.\n");
        assert_eq!(delta.tool_calls.len(), 1);
        assert_eq!(delta.tool_calls[0].name, "bash");
        let parsed: Value = serde_json::from_str(&delta.tool_calls[0].arguments).unwrap();
        // `string="true"` preserves `"123"` as string; `string="false"` parses `30` as number.
        assert_eq!(parsed["cmd"], "123");
        assert_eq!(parsed["timeout"], 30);

        // 2. Classic DeepSeek `<｜tool▁calls▁begin｜>` tool-call parsing.
        let mut classic = vec![
            d.think_end.unwrap(),
            d.tool_calls_begin.unwrap(),
            d.tool_call_begin.unwrap(),
        ];
        classic.extend(vocab.encode("function"));
        classic.push(d.tool_sep.unwrap());
        classic.extend(vocab.encode("read_file\n```json\n{\"path\":\"Cargo.toml\"}\n```"));
        classic.push(d.tool_call_end.unwrap());
        classic.push(d.tool_calls_end.unwrap());
        classic.push(d.eos);

        let mut p2 = Parser::new(&vocab, &Ending::Generate);
        let mut d2 = Delta::default();
        for &id in &classic {
            p2.push_into(&vocab, &[id], &mut d2);
        }
        p2.finish_into(&vocab, &mut d2);
        assert_eq!(d2.content, "");
        assert_eq!(d2.tool_calls.len(), 1);
        assert_eq!(d2.tool_calls[0].name, "read_file");
        assert_eq!(d2.tool_calls[0].arguments, r#"{"path":"Cargo.toml"}"#);
    }
}
