//! Chat message validation, thinking/effort parsing, content parts, tool formatting,
//! and deterministic canonical JSON serialization.

use serde_json::{Map, Value};

use crate::serve::invalid::{InvalidRequest, one_of};

use super::{DEFAULT_EFFORT, EFFORTS, Ending, ROLES, Thinking};

pub(super) fn check_continue_last_assistant(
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

pub(super) fn message_role(message: &Value) -> Result<&str, InvalidRequest> {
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
pub(super) fn extract_text_content(message: &Value) -> Result<String, InvalidRequest> {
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
pub(super) const MAX_EFFORT: f64 = 0.99;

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
pub(super) fn effort_text(effort: f64) -> String {
    if effort == 0.0 {
        "0".to_owned()
    } else {
        effort.to_string()
    }
}

/// A string field of `message` that is present and not empty.
pub(super) fn non_empty<'a>(message: &'a Value, key: &str) -> Option<&'a str> {
    message
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

/// Fallback scan for a tool call id that appeared after its tool message.
pub(super) fn tool_name<'a>(messages: &'a [Value], id: &str) -> Option<&'a str> {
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
pub(super) enum Part<'a> {
    Text(&'a str),
    Image(&'a Value),
    Video(&'a Value),
}

/// The parts of a message's content, a block each; an empty string is left out when
/// `skip_empty`.
pub(super) fn parts(message: &Value, skip_empty: bool) -> Result<Vec<Part<'_>>, InvalidRequest> {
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
pub(super) const PART_TYPES: [&str; 8] = [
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
pub(super) fn content_part(part: &Value) -> Result<Part<'_>, InvalidRequest> {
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
pub(super) fn validate_tool_ending(
    tools: &[Value],
    ending: &Ending<'_>,
) -> Result<(), InvalidRequest> {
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
pub(super) fn format_xml_tool_call(name: &str, args: &Map<String, Value>) -> String {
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
pub(super) fn tool_spec(tool: &Value) -> Result<Value, InvalidRequest> {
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
pub(super) fn is_empty(value: &Value) -> bool {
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
pub(super) fn tool_call(call: &Value) -> Result<(&str, Map<String, Value>), InvalidRequest> {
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

pub(super) fn write_canonical(value: &Value, out: &mut Vec<u8>) {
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

pub(super) fn write_canonical_map(map: &Map<String, Value>, out: &mut Vec<u8>) {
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
