//! End-to-end integration tests exercising Siphon's public Rust library API (`siphon_cli`).

use std::ops::ControlFlow;

use serde_json::json;
use siphon_cli::{
    BatchModel, ChatRequest, Finish, SamplingParams, Siphon, SpecStepOutput,
    chat::{ChatProtocol, Ending, Vocab},
    parse::{Delta, Parser},
};
use tokenizers::Tokenizer;

fn build_chatml_vocab() -> Vocab {
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 20, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 21, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 22, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 23, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 24, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 25, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 26, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "system": 1,
                "user": 2,
                "assistant": 3,
                "Hello": 4,
                "hmm": 5,
                "world": 6,
                "STOP": 7,
                "tail": 8,
                "{\"name\":\"lookup\",\"arguments\":{\"q\":\"rust\"}}": 9
            }
        }
    });
    let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).expect("valid tokenizer");
    Vocab::from_tokenizer(tok).expect("load ChatML vocab")
}

struct ScriptedModel {
    script: Vec<u32>,
    cursor: usize,
    pos: usize,
}

impl ScriptedModel {
    fn new(script: Vec<u32>) -> Self {
        Self {
            script,
            cursor: 0,
            pos: 0,
        }
    }

    fn next_token(&mut self) -> u32 {
        let tok = self
            .script
            .get(self.cursor)
            .copied()
            .unwrap_or(*self.script.last().expect("non-empty script"));
        self.cursor += 1;
        self.pos += 1;
        tok
    }
}

impl BatchModel for ScriptedModel {
    type Sampling = u64;

    fn name(&self) -> &'static str {
        "scripted"
    }

    fn max_batch(&self) -> usize {
        2
    }

    fn capacity(&self) -> usize {
        256
    }

    fn has_spec(&self) -> bool {
        false
    }

    fn make_sampling(&self, sampling: SamplingParams) -> anyhow::Result<Self::Sampling> {
        Ok(sampling.seed)
    }

    fn prefill_slot(
        &mut self,
        _slot: usize,
        prompt: &[u32],
        _sampling: Self::Sampling,
    ) -> anyhow::Result<u32> {
        self.cursor = 0;
        self.pos = prompt.len();
        Ok(self.next_token())
    }

    fn slot_position(&self, _slot: usize) -> usize {
        self.pos
    }

    fn spec_step_solo(
        &mut self,
        _slot: usize,
        _token: u32,
        _max_remaining: usize,
        _sampling: Self::Sampling,
    ) -> anyhow::Result<SpecStepOutput> {
        Ok(SpecStepOutput {
            tokens: vec![self.next_token()],
            drafted: 0,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        _tokens: &[u32],
        _samplings: &[Self::Sampling],
    ) -> anyhow::Result<Vec<u32>> {
        Ok(slots.iter().map(|_| self.next_token()).collect())
    }
}

#[test]
fn sdk_chat_parses_reasoning_content_and_tool_calls() {
    let vocab = build_chatml_vocab();
    let ChatProtocol::ChatMl(q) = vocab.protocol else {
        panic!("expected ChatML protocol");
    };
    let script = vec![
        5, // "hmm" (inside <think>)
        q.think_end.unwrap(),
        6, // "world" (visible content)
        q.tool_call_start.unwrap(),
        9, // {"name":"lookup","arguments":{"q":"rust"}}
        q.tool_call_end.unwrap(),
        q.im_end,
    ];
    let rt = Siphon::from_batch_model("test-chatml", vocab, ScriptedModel::new(script), 256, 2)
        .expect("start SDK runtime");

    let mut streamed_content = String::new();
    let req = ChatRequest::user("Hello").with_greedy().with_max_tokens(32);
    let reply = rt
        .chat_stream(&req, |delta| {
            streamed_content.push_str(&delta.content);
            ControlFlow::Continue(())
        })
        .expect("run chat_stream");

    assert_eq!(reply.reasoning, "hmm");
    assert_eq!(reply.content, "world");
    assert_eq!(streamed_content, "world");
    assert_eq!(reply.tool_calls.len(), 1);
    assert_eq!(reply.tool_calls[0].name, "lookup");
    assert_eq!(reply.tool_calls[0].arguments, r#"{"q":"rust"}"#);
    assert_eq!(reply.finish, Finish::Stop);
    assert_eq!(rt.stop(), "scripted engine stopped");
}

#[test]
fn sdk_chat_honors_stop_strings() {
    let vocab = build_chatml_vocab();
    let ChatProtocol::ChatMl(q) = vocab.protocol else {
        panic!("expected ChatML protocol");
    };
    let script = vec![q.think_end.unwrap(), 6, 7, 8, q.im_end]; // world STOP tail
    let rt = Siphon::from_batch_model("test-stop", vocab, ScriptedModel::new(script), 256, 1)
        .expect("start SDK runtime");

    let req = ChatRequest::user("Hello")
        .with_greedy()
        .with_stop(vec!["STOP".to_owned()]);
    let reply = rt.chat(&req).expect("run chat with stop");

    assert_eq!(reply.content, "world ");
    assert_eq!(reply.matched_stop.as_deref(), Some("STOP"));
    assert_eq!(reply.finish, Finish::Stop);
    let _ = rt.stop();
}

#[test]
fn gemma_deepseek_and_generic_protocols_detect_and_roundtrip() {
    // Gemma
    let gemma_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 11, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 12, "content": "<start_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 13, "content": "<end_of_turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "user": 1, "model": 2, "Hi": 3, "Ok": 4}}
    });
    let gemma =
        Vocab::from_tokenizer(Tokenizer::from_bytes(gemma_json.to_string().as_bytes()).unwrap())
            .expect("load Gemma vocab");
    let ChatProtocol::Gemma(g) = gemma.protocol else {
        panic!("expected Gemma protocol");
    };
    let rendered = gemma
        .render_to(
            &[json!({"role": "user", "content": "Hi"})],
            &[],
            0.9,
            &Ending::Generate,
        )
        .expect("render Gemma");
    assert_eq!(rendered.first().copied(), g.bos);
    assert!(rendered.contains(&g.start_of_turn));
    let mut parser = Parser::new(&gemma, &Ending::Generate);
    let mut delta = Delta::default();
    parser.push_into(&gemma, &[4, g.end_of_turn], &mut delta);
    parser.finish_into(&gemma, &mut delta);
    assert_eq!(delta.content, "Ok");

    // DeepSeek with <think>
    let ds_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 12, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 13, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 14, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 15, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "Hi": 1, "plan": 2, "done": 3}}
    });
    let ds = Vocab::from_tokenizer(Tokenizer::from_bytes(ds_json.to_string().as_bytes()).unwrap())
        .expect("load DeepSeek vocab");
    let ChatProtocol::DeepSeek(d) = ds.protocol else {
        panic!("expected DeepSeek protocol");
    };
    let mut parser = Parser::new(&ds, &Ending::Generate);
    let mut delta = Delta::default();
    parser.push_into(&ds, &[2, d.think_end.unwrap(), 3, d.eos], &mut delta);
    parser.finish_into(&ds, &mut delta);
    assert_eq!(delta.reasoning, "plan");
    assert_eq!(delta.content, "done");

    // Generic EOS-only fallback
    let gen_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 10, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "User:": 1, "Assistant:": 2, "Hi": 3, "Reply": 4}}
    });
    let generic =
        Vocab::from_tokenizer(Tokenizer::from_bytes(gen_json.to_string().as_bytes()).unwrap())
            .expect("load Generic vocab");
    assert!(matches!(generic.protocol, ChatProtocol::Generic(_)));
    let mut parser = Parser::new(&generic, &Ending::Generate);
    let mut delta = Delta::default();
    parser.push_into(&generic, &[4, 10], &mut delta);
    parser.finish_into(&generic, &mut delta);
    assert_eq!(delta.content, "Reply");
}
