//! Protocol-specific chat prompt renderers (Inkling 2, ChatML/Qwen, Llama 3, Gemma,
//! DeepSeek, Mistral 5 / Tekken, Muse Glimmer 1.5, and Generic fallback).

mod chatml;
mod deepseek_mistral;
mod generic_hy41;

use serde_json::Value;

use crate::serve::invalid::{InvalidRequest, one_of};

use super::{
    Ending, OFF_THOUGHT, Special, Vocab,
    messages::{
        canonical_json, non_empty, tool_call, tool_function_name, tool_spec, write_canonical_map,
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
}
