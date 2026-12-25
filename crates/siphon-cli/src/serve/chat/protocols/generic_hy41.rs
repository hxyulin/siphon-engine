//! Meta Muse Glimmer 1.5 and Generic HF fallback (including Tencent Hy4.1-flash) renderers.

use std::{collections::HashMap, fmt::Write as _};

use serde_json::{Map, Value};

use crate::serve::{invalid::InvalidRequest, vision::Collector};

use super::super::{
    Ending, GenericChatTemplate, GenericSpecial, MuseGlimmerSpecial, Rendered, Vocab,
    messages::{
        Part, check_continue_last_assistant, extract_text_content, message_role, parts, tool_call,
    },
};

impl Vocab {
    #[expect(
        clippy::too_many_lines,
        reason = "renders Muse Glimmer 1.5 system, ATEM tools, reasoning strength, recipients, and turns"
    )]
    pub(in crate::serve::chat) fn render_muse_glimmer(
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
    pub(in crate::serve::chat) fn render_generic(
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
