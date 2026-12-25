//! DeepSeek (V2 / V3 / R1 / V4.1 DSML) and Mistral 5 (Tekken v15) chat prompt renderers.

use serde_json::Value;

use crate::serve::invalid::InvalidRequest;

use super::super::{
    DeepSeekSpecial, Ending, Mistral5Special, Rendered, Vocab,
    messages::{
        check_continue_last_assistant, extract_text_content, message_role, tool_call,
        write_canonical_map,
    },
};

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
    pub(in crate::serve::chat) fn render_deepseek(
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
    pub(in crate::serve::chat) fn render_mistral5(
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
}
