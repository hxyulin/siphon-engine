//! Protocol-specific chat prompt renderers (Inkling 2, ChatML/Qwen, Llama 3, Gemma,
//! DeepSeek, Mistral 5 / Tekken, Muse Glimmer 1.5, and Generic fallback).

use std::{collections::HashMap, fmt::Write as _};

use serde_json::{Map, Value};

use crate::serve::{
    invalid::{InvalidRequest, one_of},
    vision::Collector,
};

use super::{
    ChatMlSpecial, DeepSeekSpecial, Ending, GemmaSpecial, GenericChatTemplate, GenericSpecial,
    Llama3Special, Mistral5Special, MuseGlimmerSpecial, OFF_THOUGHT, ROLES, Rendered, Special,
    Vocab,
    messages::{
        Part, canonical_json, check_continue_last_assistant, extract_text_content,
        format_xml_tool_call, message_role, non_empty, parts, tool_call, tool_function_name,
        tool_spec, write_canonical_map,
    },
};

impl Vocab {
    /// Appends one Inkling block: `header`, the content kind `kind`, `text` and the end marker.
    pub(super) fn block(
        &self,
        s: Special,
        ids: &mut Vec<u32>,
        header: &[u32],
        kind: u32,
        text: &str,
    ) {
        ids.extend_from_slice(header);
        ids.push(kind);
        self.encode_into(text, ids);
        ids.push(s.end_message);
    }

    /// Appends the system block that declares `tools`.
    pub(super) fn declare_tools(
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
    pub(super) fn end(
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
    pub(super) fn tool_call_block(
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
    pub(super) fn render_chatml(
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
        let emit_effort = q.reasoning_effort_prompt && has_thinking;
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

        // Emit leading system turn for Qwen 4 reasoning effort (only when enabled) and/or tools.
        if emit_effort || !tools.is_empty() {
            ids.push(q.im_start);
            self.encode_into("system\n", &mut ids);
            if emit_effort {
                self.encode_into(
                    &format!("Reasoning effort is set to {effort_label}."),
                    &mut ids,
                );
            }
            if !tools.is_empty() {
                let prefix = if emit_effort { "\n\n" } else { "" };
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
                    if q.think_newline {
                        self.encode_into("\n", &mut ids);
                    }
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
    pub(super) fn render_llama3(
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
    pub(super) fn render_gemma(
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
}

fn escape_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

impl Vocab {
    /// Emits a DSML tag such as `<｜DSML｜function_calls>` using the exact `｜DSML｜` token ID.
    fn push_dsml_tag(&self, d: DeepSeekSpecial, open: &str, body: &str, ids: &mut Vec<u32>) {
        self.encode_into(open, ids);
        if let Some(m) = d.dsml_marker {
            ids.push(m);
        } else {
            self.encode_into("｜DSML｜", ids);
        }
        self.encode_into(body, ids);
    }

    /// Formats one assistant tool call in DeepSeek-V4.1 DSML format.
    fn push_dsml_invoke(
        &self,
        d: DeepSeekSpecial,
        name: &str,
        args: &serde_json::Map<String, Value>,
        ids: &mut Vec<u32>,
    ) {
        let escaped_name = escape_attr(name);
        self.push_dsml_tag(d, "<", &format!("invoke name=\"{escaped_name}\">\n"), ids);
        for (k, v) in args {
            let escaped_k = escape_attr(k);
            let (is_str, val_str) = match v {
                Value::String(s) => ("true", s.clone()),
                other => ("false", other.to_string()),
            };
            self.push_dsml_tag(
                d,
                "<",
                &format!("parameter name=\"{escaped_k}\" string=\"{is_str}\">"),
                ids,
            );
            self.encode_into(&val_str, ids);
            self.push_dsml_tag(d, "</", "parameter>\n", ids);
        }
        self.push_dsml_tag(d, "</", "invoke>\n", ids);
    }

    /// Renders OpenAI chat messages using the DeepSeek `<｜User｜>` / `<｜Assistant｜>` protocol
    /// (supporting DeepSeek-V3/R1 classic tool tokens and DeepSeek-V4.1 DSML tool calling, plus
    /// `<think>` / `</think>` reasoning control).
    #[expect(
        clippy::too_many_lines,
        reason = "renders DeepSeek system prefix, DSML/classic tool schemas, multi-turn history, and endings"
    )]
    pub(super) fn render_deepseek(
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

        // DeepSeek-V3/R1/V4.1 place the system prompt directly after `<｜begin▁of▁sentence｜>`
        // (note `<｜System｜>` token 128799 is repurposed as `dspark_noise_token_id` on V4.1).
        let mut leading_sys_end = 0usize;
        let mut system_text = String::new();
        for (i, message) in messages.iter().enumerate() {
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            if !matches!(role, "system" | "developer") {
                break;
            }
            let text = extract_text_content(message).map_err(at)?;
            if !text.is_empty() {
                if !system_text.is_empty() {
                    system_text.push_str("\n\n");
                }
                system_text.push_str(&text);
            }
            leading_sys_end = i + 1;
        }
        if !system_text.is_empty() {
            self.encode_into(&system_text, &mut ids);
        }

        if !tools.is_empty() {
            if !system_text.is_empty() {
                self.encode_into("\n\n", &mut ids);
            }
            if d.dsml_marker.is_some() {
                self.encode_into(
                    "## Tools\n\n\
                     You have access to a set of tools you can use to answer the user's question.\n\
                     You can invoke functions by writing a \"",
                    &mut ids,
                );
                self.push_dsml_tag(d, "<", "function_calls>", &mut ids);
                self.encode_into(
                    "\" block like the following as part of your reply:\n",
                    &mut ids,
                );
                self.push_dsml_tag(d, "<", "function_calls>\n", &mut ids);
                self.push_dsml_tag(d, "<", "invoke name=\"$FUNCTION_NAME\">\n", &mut ids);
                self.push_dsml_tag(
                    d,
                    "<",
                    "parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE",
                    &mut ids,
                );
                self.push_dsml_tag(d, "</", "parameter>\n", &mut ids);
                self.push_dsml_tag(d, "</", "invoke>\n", &mut ids);
                self.push_dsml_tag(d, "</", "function_calls>\n\n", &mut ids);
                self.encode_into(
                    "String parameters must set string=\"true\" with raw unquoted values; numbers, booleans, arrays, and objects must set string=\"false\" with JSON values.\n\n\
                     Here are the available tools:\n",
                    &mut ids,
                );
                self.push_dsml_tag(d, "<", "function_declarations>\n", &mut ids);
                for t in tools {
                    self.encode_into(&t.to_string(), &mut ids);
                    self.encode_into("\n", &mut ids);
                }
                self.push_dsml_tag(d, "</", "function_declarations>\n", &mut ids);
            } else {
                self.encode_into("Available functions:\n", &mut ids);
                for t in tools {
                    self.encode_into(&t.to_string(), &mut ids);
                    self.encode_into("\n", &mut ids);
                }
                self.encode_into("\n", &mut ids);
            }
        } else if !system_text.is_empty() {
            self.encode_into("\n", &mut ids);
        }

        let mut i = leading_sys_end;
        while i < messages.len() {
            let message = &messages[i];
            let open = continuing && i + 1 == messages.len();
            let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
            let role = message_role(message).map_err(at)?;
            match role {
                "system" | "developer" => {
                    let text = extract_text_content(message).map_err(at)?;
                    self.encode_into(&text, &mut ids);
                    self.encode_into("\n", &mut ids);
                    i += 1;
                }
                "user" => {
                    let text = extract_text_content(message).map_err(at)?;
                    ids.push(d.user);
                    self.encode_into(&text, &mut ids);
                    i += 1;
                }
                "tool" => {
                    // Group consecutive tool responses into one block.
                    let mut group_texts = Vec::new();
                    while i < messages.len() {
                        let m_at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                        if message_role(&messages[i]).map_err(m_at)? != "tool" {
                            break;
                        }
                        group_texts.push(extract_text_content(&messages[i]).map_err(m_at)?);
                        i += 1;
                    }
                    if d.dsml_marker.is_some() {
                        self.encode_into("\n<function_results>\n", &mut ids);
                        for t in &group_texts {
                            self.encode_into("<result>", &mut ids);
                            self.encode_into(t, &mut ids);
                            self.encode_into("</result>\n", &mut ids);
                        }
                        self.encode_into("</function_results>", &mut ids);
                    } else if let (Some(obs), Some(obe), Some(ob), Some(oe)) = (
                        d.tool_outputs_begin,
                        d.tool_outputs_end,
                        d.tool_output_begin,
                        d.tool_output_end,
                    ) {
                        ids.push(obs);
                        for t in &group_texts {
                            ids.push(ob);
                            self.encode_into(t, &mut ids);
                            ids.push(oe);
                        }
                        ids.push(obe);
                    } else {
                        for t in &group_texts {
                            ids.push(d.user);
                            self.encode_into(t, &mut ids);
                        }
                    }
                }
                "assistant" => {
                    let text = extract_text_content(message).map_err(at)?;
                    ids.push(d.assistant);
                    self.encode_into(&text, &mut ids);
                    let calls = message
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .filter(|c| !c.is_empty());
                    if let Some(calls) = calls {
                        if d.dsml_marker.is_some() {
                            if !text.is_empty() && !text.ends_with('\n') {
                                self.encode_into("\n", &mut ids);
                            }
                            self.push_dsml_tag(d, "<", "function_calls>\n", &mut ids);
                            for (k, call) in calls.iter().enumerate() {
                                let (name, args) = tool_call(call)
                                    .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                                self.push_dsml_invoke(d, name, &args, &mut ids);
                            }
                            self.push_dsml_tag(d, "</", "function_calls>", &mut ids);
                        } else if let (Some(tcs_b), Some(tcs_e), Some(tc_b), Some(tc_e)) = (
                            d.tool_calls_begin,
                            d.tool_calls_end,
                            d.tool_call_begin,
                            d.tool_call_end,
                        ) {
                            ids.push(tcs_b);
                            for (k, call) in calls.iter().enumerate() {
                                let (name, args) = tool_call(call)
                                    .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                                ids.push(tc_b);
                                self.encode_into("function", &mut ids);
                                if let Some(sep) = d.tool_sep {
                                    ids.push(sep);
                                } else {
                                    self.encode_into("\n", &mut ids);
                                }
                                self.encode_into(name, &mut ids);
                                self.encode_into("\n```json\n", &mut ids);
                                let mut payload = Vec::with_capacity(64);
                                write_canonical_map(&args, &mut payload);
                                let payload = String::from_utf8(payload)
                                    .expect("serde_json emits valid UTF-8");
                                self.encode_into(&payload, &mut ids);
                                self.encode_into("\n```", &mut ids);
                                ids.push(tc_e);
                            }
                            ids.push(tcs_e);
                        } else {
                            for (k, call) in calls.iter().enumerate() {
                                let (name, args) = tool_call(call)
                                    .map_err(|e| at(e.within(format_args!("tool_calls[{k}]"))))?;
                                let mut payload = Vec::with_capacity(64);
                                payload.extend_from_slice(br#"{"name":"#);
                                let _ = serde_json::to_writer(&mut payload, name);
                                payload.extend_from_slice(br#","arguments":"#);
                                write_canonical_map(&args, &mut payload);
                                payload.push(b'}');
                                let payload = String::from_utf8(payload)
                                    .expect("serde_json emits valid UTF-8");
                                self.encode_into(&payload, &mut ids);
                            }
                        }
                    }
                    let next_is_tool = messages
                        .get(i + 1)
                        .and_then(|m| m.get("role"))
                        .and_then(Value::as_str)
                        == Some("tool");
                    if !(open || calls.is_some() && next_is_tool) {
                        ids.push(d.eos);
                    }
                    i += 1;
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
            Ending::Answer => {
                ids.push(d.assistant);
                if let (Some(ts), Some(te)) = (d.think_start, d.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
            }
            Ending::AnyCall => {
                ids.push(d.assistant);
                if let (Some(ts), Some(te)) = (d.think_start, d.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
                if d.dsml_marker.is_some() {
                    self.push_dsml_tag(d, "<", "function_calls>\n", &mut ids);
                } else if let Some(tcb) = d.tool_calls_begin {
                    ids.push(tcb);
                }
            }
            Ending::Call(name) => {
                ids.push(d.assistant);
                if let (Some(ts), Some(te)) = (d.think_start, d.think_end) {
                    ids.push(ts);
                    ids.push(te);
                }
                if d.dsml_marker.is_some() {
                    self.push_dsml_tag(d, "<", "function_calls>\n", &mut ids);
                    let escaped = escape_attr(name);
                    self.push_dsml_tag(d, "<", &format!("invoke name=\"{escaped}\">\n"), &mut ids);
                } else {
                    self.encode_into("{\"name\":", &mut ids);
                    let quoted = serde_json::to_string(name).expect("string JSON encodes");
                    self.encode_into(&quoted, &mut ids);
                    self.encode_into(",\"arguments\":", &mut ids);
                }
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
    pub(super) fn render_mistral5(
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
    pub(super) fn render_muse_glimmer(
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

    /// Fallback chat rendering for tokenizers without registered special chat control tokens,
    /// using the [`GenericChatTemplate`] auto-selected from `tokenizer_config.json` / `model_type`.
    #[expect(
        clippy::too_many_lines,
        reason = "handles Plain, ChatML, Llama3, Gemma, and Mistral [INST] fallback templates"
    )]
    pub(super) fn render_generic(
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

        match g.template {
            GenericChatTemplate::ChatMl => {
                if !tools.is_empty() {
                    self.encode_into("<|im_start|>system\nAvailable functions:\n", &mut ids);
                    for t in tools {
                        self.encode_into(&t.to_string(), &mut ids);
                        self.encode_into("\n", &mut ids);
                    }
                    self.encode_into("<|im_end|>\n", &mut ids);
                }
                for (i, message) in messages.iter().enumerate() {
                    let open = continuing && i + 1 == messages.len();
                    let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                    let role = match message_role(message).map_err(at)? {
                        "developer" => "system",
                        other => other,
                    };
                    let text = extract_text_content(message).map_err(at)?;
                    self.encode_into("<|im_start|>", &mut ids);
                    self.encode_into(role, &mut ids);
                    self.encode_into("\n", &mut ids);
                    self.encode_into(&text, &mut ids);
                    if !open {
                        self.encode_into("<|im_end|>\n", &mut ids);
                    }
                }
                if !matches!(ending, Ending::Bare | Ending::Continue) {
                    self.encode_into("<|im_start|>assistant\n", &mut ids);
                }
            }
            GenericChatTemplate::Llama3 => {
                if !tools.is_empty() {
                    self.encode_into(
                        "<|start_header_id|>system<|end_header_id|>\n\nAvailable functions:\n",
                        &mut ids,
                    );
                    for t in tools {
                        self.encode_into(&t.to_string(), &mut ids);
                        self.encode_into("\n", &mut ids);
                    }
                    self.encode_into("<|eot_id|>", &mut ids);
                }
                for (i, message) in messages.iter().enumerate() {
                    let open = continuing && i + 1 == messages.len();
                    let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                    let role = match message_role(message).map_err(at)? {
                        "developer" => "system",
                        "tool" => "ipython",
                        other => other,
                    };
                    let text = extract_text_content(message).map_err(at)?;
                    self.encode_into("<|start_header_id|>", &mut ids);
                    self.encode_into(role, &mut ids);
                    self.encode_into("<|end_header_id|>\n\n", &mut ids);
                    self.encode_into(&text, &mut ids);
                    if !open {
                        self.encode_into("<|eot_id|>", &mut ids);
                    }
                }
                if !matches!(ending, Ending::Bare | Ending::Continue) {
                    self.encode_into(
                        "<|start_header_id|>assistant<|end_header_id|>\n\n",
                        &mut ids,
                    );
                }
            }
            GenericChatTemplate::Gemma => {
                for (i, message) in messages.iter().enumerate() {
                    let open = continuing && i + 1 == messages.len();
                    let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                    let role = match message_role(message).map_err(at)? {
                        "assistant" => "model",
                        _ => "user",
                    };
                    let text = extract_text_content(message).map_err(at)?;
                    self.encode_into("<start_of_turn>", &mut ids);
                    self.encode_into(role, &mut ids);
                    self.encode_into("\n", &mut ids);
                    self.encode_into(&text, &mut ids);
                    if !open {
                        self.encode_into("<end_of_turn>\n", &mut ids);
                    }
                }
                if !matches!(ending, Ending::Bare | Ending::Continue) {
                    self.encode_into("<start_of_turn>model\n", &mut ids);
                }
            }
            GenericChatTemplate::MistralInst => {
                let mut pending_sys = String::new();
                for (i, message) in messages.iter().enumerate() {
                    let open = continuing && i + 1 == messages.len();
                    let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                    let role = message_role(message).map_err(at)?;
                    let text = extract_text_content(message).map_err(at)?;
                    match role {
                        "system" | "developer" => {
                            if !pending_sys.is_empty() {
                                pending_sys.push_str("\n\n");
                            }
                            pending_sys.push_str(&text);
                        }
                        "user" | "tool" => {
                            self.encode_into("[INST] ", &mut ids);
                            if !pending_sys.is_empty() {
                                self.encode_into(&pending_sys, &mut ids);
                                self.encode_into("\n\n", &mut ids);
                                pending_sys.clear();
                            }
                            self.encode_into(&text, &mut ids);
                            self.encode_into(" [/INST]", &mut ids);
                        }
                        "assistant" => {
                            self.encode_into(&text, &mut ids);
                            if !open {
                                ids.push(g.eos);
                            }
                        }
                        _ => unreachable!("validated by message_role"),
                    }
                }
            }
            GenericChatTemplate::Hy41 => {
                // Emit special token IDs directly (never via `encode_into`, which disables
                // special-token matching in HF `encode_fast(..., false)` and would BPE-split
                // `<｜hy_start:opensource｜>` etc. into ~10 literal subword tokens each!).
                let push_or_enc = |tok: Option<u32>, fallback: &str, out: &mut Vec<u32>| {
                    if let Some(id) = tok {
                        out.push(id);
                    } else {
                        self.encode_into(fallback, out);
                    }
                };
                let effort_str = if matches!(ending, Ending::Answer) {
                    "reasoning_effort:no_think"
                } else {
                    "reasoning_effort:high"
                };
                // Ensure a leading system block with `<｜reasoning_mode:opensource｜>reasoning_effort:...`
                // as required by `HYV4Flash` `chat_template.jinja`.
                let has_sys = messages
                    .first()
                    .and_then(|m| message_role(m).ok())
                    .is_some_and(|r| r == "system" || r == "developer");
                if !has_sys {
                    push_or_enc(g.hy_start, "<｜hy_start:opensource｜>", &mut ids);
                    self.encode_into("system", &mut ids);
                    push_or_enc(g.hy_middle, "<｜hy_middle:opensource｜>", &mut ids);
                    push_or_enc(
                        g.hy_reasoning_mode,
                        "<｜reasoning_mode:opensource｜>",
                        &mut ids,
                    );
                    self.encode_into(effort_str, &mut ids);
                    ids.push(g.eos);
                }
                for (i, message) in messages.iter().enumerate() {
                    let open = continuing && i + 1 == messages.len();
                    let at = |e: InvalidRequest| e.within(format_args!("messages[{i}]"));
                    let role = message_role(message).map_err(at)?;
                    let text = extract_text_content(message).map_err(at)?;
                    let wire_role = if role == "developer" { "system" } else { role };
                    push_or_enc(g.hy_start, "<｜hy_start:opensource｜>", &mut ids);
                    self.encode_into(wire_role, &mut ids);
                    push_or_enc(g.hy_middle, "<｜hy_middle:opensource｜>", &mut ids);
                    self.encode_into(&text, &mut ids);
                    if i == 0 && has_sys {
                        push_or_enc(
                            g.hy_reasoning_mode,
                            "<｜reasoning_mode:opensource｜>",
                            &mut ids,
                        );
                        self.encode_into(effort_str, &mut ids);
                    }
                    if !open {
                        ids.push(g.eos);
                    }
                }
                if !continuing {
                    push_or_enc(g.hy_start, "<｜hy_start:opensource｜>", &mut ids);
                    self.encode_into("assistant", &mut ids);
                    push_or_enc(g.hy_middle, "<｜hy_middle:opensource｜>", &mut ids);
                    push_or_enc(g.think_start, "<think:opensource>", &mut ids);
                    if matches!(ending, Ending::Answer) {
                        push_or_enc(g.think_end, "</think:opensource>", &mut ids);
                    }
                }
            }
            GenericChatTemplate::Plain => {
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
            }
        }
        Ok(Rendered {
            ids,
            images: Vec::new(),
        })
    }
}
