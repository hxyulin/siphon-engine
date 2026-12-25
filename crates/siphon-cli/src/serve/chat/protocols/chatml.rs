//! ChatML (Qwen / Nemotron-H), Meta Llama 3, and Google Gemma chat prompt renderers.

use serde_json::Value;

use crate::serve::{
    invalid::{InvalidRequest, one_of},
    vision::Collector,
};

use super::super::{
    ChatMlSpecial, Ending, GemmaSpecial, Llama3Special, ROLES, Rendered, Vocab,
    messages::{
        Part, check_continue_last_assistant, extract_text_content, format_xml_tool_call,
        message_role, parts, tool_call, write_canonical_map,
    },
};

impl Vocab {
    /// Renders OpenAI chat messages using the ChatML `<|im_start|>` / `<|im_end|>` protocol
    /// (with optional `<think>` reasoning and `<tool_call>` framing for Qwen 3 / Qwen 4).
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors the ChatML / Qwen chat template in one linear pass"
    )]
    pub(in crate::serve::chat) fn render_chatml(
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
    pub(in crate::serve::chat) fn render_llama3(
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
    pub(in crate::serve::chat) fn render_gemma(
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
