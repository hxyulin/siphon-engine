use serde_json::json;

use super::codec::byte_level_inverse;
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

fn synthetic_tokenizer_with_specials(specials: &[&str]) -> Tokenizer {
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
    tok
}

#[test]
fn generic_hf_chat_template_auto_selects_and_renders_across_all_families() {
    let msgs = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Hi"}),
    ];

    // 1. Llama 3 native special tokens
    let llama_tok = synthetic_tokenizer_with_specials(&[
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]);
    let llama_vocab = Vocab::from_tokenizer(llama_tok).unwrap();
    assert!(matches!(llama_vocab.protocol, ChatProtocol::Llama3(_)));
    let llama_out = llama_vocab.decode(&llama_vocab.render(&msgs, &[], 0.0).unwrap());
    assert!(llama_out.contains("<|start_header_id|>user<|end_header_id|>"));
    assert!(llama_out.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

    // 2. Qwen 3 ChatML native special tokens
    let qwen_tok =
        synthetic_tokenizer_with_specials(&["<|endoftext|>", "<|im_start|>", "<|im_end|>"]);
    let qwen_vocab = Vocab::from_tokenizer(qwen_tok).unwrap();
    assert!(matches!(qwen_vocab.protocol, ChatProtocol::ChatMl(_)));
    let qwen_out = qwen_vocab.decode(&qwen_vocab.render(&msgs, &[], 0.0).unwrap());
    assert!(qwen_out.contains("<|im_start|>user\nHi<|im_end|>"));

    // 3. Gemma 3 native turn markers
    let gemma_tok =
        synthetic_tokenizer_with_specials(&["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"]);
    let gemma_vocab = Vocab::from_tokenizer(gemma_tok).unwrap();
    assert!(matches!(gemma_vocab.protocol, ChatProtocol::Gemma(_)));
    let gemma_out = gemma_vocab.decode(&gemma_vocab.render(&msgs, &[], 0.0).unwrap());
    assert!(gemma_out.contains("<start_of_turn>user\n"));
    assert!(gemma_out.ends_with("<start_of_turn>model\n"));

    // 4. Generic fallback auto-selected from tokenizer_config.json / model_type for Mistral, ChatML, Llama3, Gemma
    let mistral_vocab = Vocab::from_tokenizer_with_hints(
        synthetic_tokenizer_with_specials(&["<s>", "</s>"]),
        Some(r#"{"chat_template": "{{ bos_token }}[INST] {{ content }} [/INST]"}"#),
        Some("mistral"),
    )
    .unwrap();
    assert!(matches!(
        mistral_vocab.protocol,
        ChatProtocol::Generic(GenericSpecial {
            template: GenericChatTemplate::MistralInst,
            ..
        })
    ));
    let mistral_out = mistral_vocab.decode(&mistral_vocab.render(&msgs, &[], 0.0).unwrap());
    assert!(mistral_out.contains("[INST] Be brief.\n\nHi [/INST]"));

    let q3_fallback = Vocab::from_tokenizer_with_hints(
        synthetic_tokenizer_with_specials(&["<|endoftext|>"]),
        None,
        Some("qwen3"),
    )
    .unwrap();
    assert!(matches!(
        q3_fallback.protocol,
        ChatProtocol::Generic(GenericSpecial {
            template: GenericChatTemplate::ChatMl,
            ..
        })
    ));
    let q3_out = q3_fallback.decode(&q3_fallback.render(&msgs, &[], 0.0).unwrap());
    assert!(q3_out.contains("<|im_start|>user\nHi<|im_end|>"));

    let g3_fallback = Vocab::from_tokenizer_with_hints(
        synthetic_tokenizer_with_specials(&["<bos>", "<eos>"]),
        None,
        Some("gemma3_text"),
    )
    .unwrap();
    assert!(matches!(
        g3_fallback.protocol,
        ChatProtocol::Generic(GenericSpecial {
            template: GenericChatTemplate::Gemma,
            ..
        })
    ));
    let g3_out = g3_fallback.decode(&g3_fallback.render(&msgs, &[], 0.0).unwrap());
    assert!(g3_out.ends_with("<start_of_turn>model\n"));

    // 5. Muse Glimmer native protocol
    let mg_tok = synthetic_tokenizer_with_specials(&[
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start|>",
        "<|message|>",
        "<|eot|>",
        "<|eom|>",
    ]);
    let mg_vocab = Vocab::from_tokenizer(mg_tok).unwrap();
    assert!(matches!(mg_vocab.protocol, ChatProtocol::MuseGlimmer(_)));
    let mg_out = mg_vocab.decode(&mg_vocab.render(&msgs, &[], 0.0).unwrap());
    assert!(mg_out.contains("<|start|>user<|message|>Hi<|eot|>"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Qwen 4 reasoning effort, Nemotron-H clean ChatML rendering, and disk Vocab::load stop IDs"
)]
fn chatml_renders_qwen4_reasoning_effort_and_nemotron_h_cleanly_with_stop_ids() {
    let msgs = vec![
        json!({"role": "system", "content": "Be concise."}),
        json!({"role": "user", "content": "2+2?"}),
    ];

    // 1. Qwen 4: emits "Reasoning effort is set to high." and ends with `<|im_start|>assistant\n<think>`
    let q4_tok = synthetic_tokenizer_with_specials(&[
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tts_pad>",
    ]);
    let q4_vocab = Vocab::from_tokenizer_with_template(
        q4_tok,
        None,
        Some("Reasoning effort is set to {{ effort }}."),
        Some("qwen4_moe"),
    )
    .unwrap();
    let ChatProtocol::ChatMl(q4_spec) = q4_vocab.protocol else {
        panic!("expected ChatML for Qwen 4");
    };
    assert!(q4_spec.reasoning_effort_prompt);
    assert!(q4_spec.xml_tool_calls);
    assert!(!q4_spec.think_newline);
    let q4_rendered = q4_vocab.decode(&q4_vocab.render(&msgs, &[], 0.9).unwrap());
    assert!(
        q4_rendered.contains("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"),
        "expected Qwen 4 reasoning effort prompt, got: {q4_rendered:?}"
    );
    assert!(
        q4_rendered.ends_with("<|im_start|>assistant\n<think>"),
        "expected Qwen 4 assistant prompt without trailing newline, got: {q4_rendered:?}"
    );
    let q4_stops = q4_vocab.stop_ids();
    assert!(q4_stops.contains(&q4_spec.im_end));
    assert!(q4_stops.contains(&q4_spec.endoftext.unwrap()));

    // 2. Nemotron-H: NO "Reasoning effort is set to ...", clean system turn + `<|im_start|>assistant\n<think>\n`,
    // and BOTH `</s>` (token 2) and `<|im_end|>` (token 11) in `stop_ids()`.
    let nh_tok = synthetic_tokenizer_with_specials(&[
        "<s>",
        "</s>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ]);
    let nh_vocab = Vocab::from_tokenizer_with_template(
        nh_tok,
        None,
        Some("{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}"),
        Some("nemotron_h"),
    )
    .unwrap();
    let ChatProtocol::ChatMl(nh_spec) = nh_vocab.protocol else {
        panic!("expected ChatML for Nemotron-H");
    };
    assert!(!nh_spec.reasoning_effort_prompt);
    assert!(nh_spec.think_newline);
    let nh_eos = nh_spec.endoftext.expect("</s> detected as endoftext");
    assert_eq!(nh_vocab.stop_ids(), vec![nh_spec.im_end, nh_eos]);

    let nh_rendered = nh_vocab.decode(&nh_vocab.render(&msgs, &[], 0.9).unwrap());
    assert!(
        !nh_rendered.contains("Reasoning effort is set to"),
        "Nemotron-H must not emit Qwen 4 reasoning effort text: {nh_rendered:?}"
    );
    assert_eq!(
        nh_rendered,
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );

    // Without system message, no spurious leading system block is emitted.
    let nh_no_sys = nh_vocab.decode(&nh_vocab.render(&msgs[1..], &[], 0.9).unwrap());
    assert_eq!(
        nh_no_sys,
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );

    // 3. End-to-end `Vocab::load` from disk with `config.json` `"eos_token_id": [2, 11]` and `chat_template.jinja`.
    let tmp = std::env::temp_dir().join(format!("siphon-nemotron-h-vocab-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let tok_disk = synthetic_tokenizer_with_specials(&[
        "<s>",
        "</s>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ]);
    tok_disk.save(tmp.join("tokenizer.json"), false).unwrap();
    std::fs::write(
        tmp.join("config.json"),
        r#"{"model_type": "nemotron_h", "eos_token_id": [2, 11]}"#,
    )
    .unwrap();
    std::fs::write(
        tmp.join("chat_template.jinja"),
        "<|im_start|>assistant\n<think>\n",
    )
    .unwrap();

    let loaded = Vocab::load(&tmp).unwrap();
    let stops = loaded.stop_ids();
    assert!(
        stops.contains(&2),
        "expected config eos_token_id 2 in {stops:?}"
    );
    assert!(
        stops.contains(&11),
        "expected config eos_token_id 11 in {stops:?}"
    );
    let loaded_out = loaded.decode(&loaded.render(&msgs, &[], 0.9).unwrap());
    assert!(!loaded_out.contains("Reasoning effort is set to"));
    assert!(loaded_out.ends_with("<|im_start|>assistant\n<think>\n"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies DeepSeek-V4.1 BOS/system/user/assistant/think and DSML multi-turn tool rendering"
)]
fn deepseek_v41_chat_template_think_and_dsml_tool_rendering() {
    use tokenizers::AddedToken;

    // Build a byte-level tokenizer mirroring DeepSeek-V4.1's exact special-token table,
    // including `"special": false` on `<｜User｜>`, `<｜Assistant｜>`, `<think>`, `</think>`,
    // and `｜DSML｜` (matching `deepseek-v41-flash-t16-102g-mac-s12/tokenizer.json`).
    let mut tok =
        synthetic_tokenizer_with_specials(&["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]);
    let _ = tok.add_tokens([
        AddedToken::from("<｜System｜>", false),
        AddedToken::from("<｜User｜>", false),
        AddedToken::from("<｜Assistant｜>", false),
        AddedToken::from("<｜tool▁calls▁begin｜>", false),
        AddedToken::from("<｜tool▁calls▁end｜>", false),
        AddedToken::from("<｜tool▁call▁begin｜>", false),
        AddedToken::from("<｜tool▁call▁end｜>", false),
        AddedToken::from("<｜tool▁outputs▁begin｜>", false),
        AddedToken::from("<｜tool▁outputs▁end｜>", false),
        AddedToken::from("<｜tool▁output▁begin｜>", false),
        AddedToken::from("<｜tool▁output▁end｜>", false),
        AddedToken::from("<｜tool▁sep｜>", false),
        AddedToken::from("<think>", false),
        AddedToken::from("</think>", false),
        AddedToken::from("｜DSML｜", false),
        AddedToken::from("<dsml:", false),
        AddedToken::from("</dsml:", false),
    ]);

    let vocab = Vocab::from_tokenizer(tok).expect("load DeepSeek-V4.1 vocab");
    let ChatProtocol::DeepSeek(d) = vocab.protocol else {
        panic!("expected DeepSeek protocol");
    };
    assert!(d.bos.is_some());
    assert!(d.think_start.is_some());
    assert!(d.think_end.is_some());
    assert!(d.dsml_marker.is_some());
    assert_eq!(vocab.think_ids(), d.think_start.zip(d.think_end));
    assert_eq!(vocab.stop_ids(), vec![d.eos]);

    // 1. Basic system + user turn: system sits directly after BOS (no `<｜System｜>` noise token),
    //    `Ending::Generate` ends with `<｜Assistant｜><think>`, and `Thinking::Off` maps to
    //    `Ending::Answer` (`<｜Assistant｜><think></think>`).
    let msgs = vec![
        json!({"role": "system", "content": "Be concise."}),
        json!({"role": "user", "content": "2+2?"}),
    ];
    let gen_ids = vocab
        .render_to(&msgs, &[], DEFAULT_EFFORT, &Ending::Generate)
        .unwrap();
    let gen_str = vocab.decode(&gen_ids);
    assert_eq!(gen_ids[0], d.bos.unwrap());
    assert!(
        !gen_str.contains("<｜System｜>"),
        "must not emit noise token <｜System｜>: {gen_str}"
    );
    assert_eq!(
        gen_str,
        "<｜begin▁of▁sentence｜>Be concise.\n<｜User｜>2+2?<｜Assistant｜><think>"
    );

    let off_ending = Thinking::Off.ending_for(vocab.protocol, Ending::Generate, &[]);
    assert!(matches!(off_ending, Ending::Answer));
    let off_ids = vocab.render_to(&msgs, &[], 0.0, &off_ending).unwrap();
    let off_str = vocab.decode(&off_ids);
    assert_eq!(
        off_str,
        "<｜begin▁of▁sentence｜>Be concise.\n<｜User｜>2+2?<｜Assistant｜><think></think>"
    );

    // 2. Multi-turn tool call + tool output history renders DSML declarations, invokes, and results.
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
        }
    })];
    let agent_msgs = vec![
        json!({"role": "system", "content": "You are a coding agent."}),
        json!({"role": "user", "content": "List files."}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"cmd\":\"ls -la\",\"timeout\":30}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml\nsrc/\n"}),
    ];
    let tool_ids = vocab
        .render_to(&agent_msgs, &tools, DEFAULT_EFFORT, &Ending::Generate)
        .unwrap();
    let tool_str = vocab.decode(&tool_ids);
    assert!(
        tool_str.contains("<｜DSML｜function_declarations>"),
        "{tool_str}"
    );
    assert!(
        tool_str.contains("<｜DSML｜invoke name=\"bash\">"),
        "{tool_str}"
    );
    assert!(
        tool_str
            .contains("<｜DSML｜parameter name=\"cmd\" string=\"true\">ls -la</｜DSML｜parameter>"),
        "{tool_str}"
    );
    assert!(
        tool_str.contains(
            "<｜DSML｜parameter name=\"timeout\" string=\"false\">30</｜DSML｜parameter>"
        ),
        "{tool_str}"
    );
    assert!(
        tool_str.contains(
            "<function_results>\n<result>Cargo.toml\nsrc/\n</result>\n</function_results>"
        ),
        "{tool_str}"
    );
    assert!(tool_str.ends_with("<｜Assistant｜><think>"), "{tool_str}");
}

#[test]
fn hy41_chat_template_emits_special_token_ids_without_bpe_splitting() {
    let tok = synthetic_tokenizer_with_specials(&[
        "<｜hy_start:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<think:opensource>",
        "</think:opensource>",
        "<｜reasoning_mode:opensource｜>",
    ]);
    let vocab = Vocab::from_tokenizer_with_hints(tok, None, Some("hy_v4_flash")).unwrap();
    let ChatProtocol::Generic(spec) = vocab.protocol else {
        panic!("expected Generic Hy41 protocol");
    };
    assert_eq!(spec.template, GenericChatTemplate::Hy41);
    let start_id = spec.hy_start.expect("hy_start id");
    let middle_id = spec.hy_middle.expect("hy_middle id");
    let mode_id = spec.hy_reasoning_mode.expect("hy_reasoning_mode id");
    let think_open = spec.think_start.expect("think_start id");
    let think_close = spec.think_end.expect("think_end id");
    let msgs = vec![json!({"role": "user", "content": "Hi"})];

    let gen_ids = vocab.render_to(&msgs, &[], 0.9, &Ending::Generate).unwrap();
    assert_eq!(gen_ids.iter().filter(|&&id| id == start_id).count(), 3);
    assert_eq!(gen_ids.iter().filter(|&&id| id == middle_id).count(), 3);
    assert_eq!(gen_ids.iter().filter(|&&id| id == spec.eos).count(), 2);
    assert_eq!(gen_ids.iter().filter(|&&id| id == mode_id).count(), 1);
    assert_eq!(*gen_ids.last().unwrap(), think_open);
    assert!(vocab.decode(&gen_ids).contains("reasoning_effort:high"));

    let off_ids = vocab.render_to(&msgs, &[], 0.0, &Ending::Answer).unwrap();
    assert_eq!(
        &off_ids[off_ids.len() - 2..],
        &[think_open, think_close],
        "no_think must close empty think tag directly"
    );
    assert!(vocab.decode(&off_ids).contains("reasoning_effort:no_think"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "guardrail verifying all six flagship chat templates emit intact special token IDs"
)]
fn all_chat_templates_never_bpe_split_special_markers() {
    use base64::Engine as _;
    use tokenizers::AddedToken;

    use crate::tokenize_cmd::detect_split_template_markers;

    let msgs = vec![
        json!({"role": "system", "content": "You are helpful."}),
        json!({"role": "user", "content": "What is 2 + 2?"}),
    ];

    // 1. Hy41
    let hy_tok = synthetic_tokenizer_with_specials(&[
        "<｜hy_start:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<think:opensource>",
        "</think:opensource>",
        "<｜reasoning_mode:opensource｜>",
    ]);
    let hy_vocab = Vocab::from_tokenizer_with_hints(hy_tok, None, Some("hy_v4_flash")).unwrap();

    // 2. ChatML (Qwen3 / Nemotron-H)
    let chatml_tok = synthetic_tokenizer_with_specials(&[
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ]);
    let chatml_vocab = Vocab::from_tokenizer_with_hints(chatml_tok, None, Some("qwen3")).unwrap();

    // 3. DeepSeek (V3 / R1 / V4.1)
    let mut ds_tok =
        synthetic_tokenizer_with_specials(&["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]);
    let _ = ds_tok.add_tokens([
        AddedToken::from("<｜User｜>", false),
        AddedToken::from("<｜Assistant｜>", false),
        AddedToken::from("<think>", false),
        AddedToken::from("</think>", false),
        AddedToken::from("｜DSML｜", false),
    ]);
    let ds_vocab = Vocab::from_tokenizer(ds_tok).unwrap();

    // 4. Llama 3
    let llama_tok = synthetic_tokenizer_with_specials(&[
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|end_of_text|>",
    ]);
    let llama_vocab = Vocab::from_tokenizer(llama_tok).unwrap();

    // 5. Mistral 5 (Tekken v15)
    let vocab_entries: Vec<Value> = (0u8..128)
        .map(|b| {
            json!({
                "rank": b,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode([b]),
            })
        })
        .collect();
    let tekken_json = json!({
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
    let m5_vocab = Vocab::from_tekken(
        TekkenTokenizer::from_json_str(&tekken_json.to_string()).expect("tekken"),
    );

    // 6. Muse Glimmer 1.5
    let mg_tok = synthetic_tokenizer_with_specials(&[
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start|>",
        "<|message|>",
        "<|eot|>",
        "<|eom|>",
    ]);
    let muse_vocab = Vocab::from_tokenizer(mg_tok).unwrap();

    for (name, vocab) in [
        ("Hy41", &hy_vocab),
        ("ChatMl", &chatml_vocab),
        ("DeepSeek", &ds_vocab),
        ("Llama3", &llama_vocab),
        ("Mistral5", &m5_vocab),
        ("MuseGlimmer", &muse_vocab),
    ] {
        for (ending_name, effort, ending) in [
            ("Generate", DEFAULT_EFFORT, Ending::Generate),
            ("Answer", 0.0, Ending::Answer),
        ] {
            let ids = vocab
                .render_to(&msgs, &[], effort, &ending)
                .unwrap_or_else(|e| panic!("{name}/{ending_name} render failed: {e:?}"));
            let warnings = detect_split_template_markers(vocab, &ids);
            assert!(
                warnings.is_empty(),
                "{name}/{ending_name} accidentally BPE-split template marker(s): {warnings:?}"
            );
            // For Mistral 5 Tekken bracket markers, confirm `[INST]` / `[/INST]` / `[SYSTEM_PROMPT]`
            // were emitted directly as single special token IDs rather than ASCII subwords.
            if let ChatProtocol::Mistral5(m) = vocab.protocol {
                assert!(ids.contains(&m.inst_start), "Mistral5 missing [INST] token");
                assert!(ids.contains(&m.inst_end), "Mistral5 missing [/INST] token");
                assert!(
                    ids.contains(&m.system_start),
                    "Mistral5 missing [SYSTEM_PROMPT] token"
                );
                assert!(
                    ids.iter().all(|&id| {
                        let p = vocab.decode(&[id]);
                        p != "[" || id != m.inst_start
                    }),
                    "Mistral5 [INST] must stay a single special token"
                );
            }
        }
    }
}
