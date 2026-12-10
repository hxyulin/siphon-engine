//! High-level ergonomic Rust SDK for running chat and token-ID generation with Siphon.
//!
//! # Example
//!
//! ```no_run
//! use siphon_cli::{ChatRequest, EngineOptions, Siphon};
//!
//! fn main() -> anyhow::Result<()> {
//!     let model_dir = "/path/to/checkpoint";
//!     let rt = Siphon::load(model_dir, &EngineOptions::for_model_dir(model_dir))?;
//!     let reply = rt.chat(&ChatRequest::user("What is 2 + 2?"))?;
//!     println!("{}", reply.content);
//!     Ok(())
//! }
//! ```

use std::{ops::ControlFlow, path::Path, sync::Arc};

use anyhow::{Context as _, bail, ensure};
use serde_json::{Value, json};
use siphon::{BatchModel, ModelConfig, SamplingParams};
use tokio::sync::mpsc::unbounded_channel;

use crate::serve::{
    chat::{DEFAULT_EFFORT, Ending, Thinking, Vocab},
    engine::{self, Engine, Event, Finish, Job, Options as EngineOptions},
    parse::{Delta, Parser, ToolCall},
    request::SamplingDefaults,
    stop::Stops,
};

/// One OpenAI-style chat message for [`ChatRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    /// Message role (`"system"`, `"developer"`, `"user"`, `"assistant"`, or `"tool"`).
    pub role: String,
    /// Plain text content of the message (used when `parts` is `None`).
    pub content: String,
    /// Optional structured OpenAI content parts (e.g., text, `image_url`, `video`, `video_url`).
    pub parts: Option<Vec<Value>>,
}

impl ChatMessage {
    /// Creates a message with an explicit role and content.
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            parts: None,
        }
    }

    /// Creates a `"user"` message with structured OpenAI multimodal content parts.
    #[must_use]
    pub fn user_parts(parts: Vec<Value>) -> Self {
        Self {
            role: "user".to_owned(),
            content: String::new(),
            parts: Some(parts),
        }
    }

    /// Creates a `"system"` message.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Creates a `"user"` message.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Creates an `"assistant"` message.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// Creates a `"tool"` message.
    #[must_use]
    pub fn tool(content: impl Into<String>) -> Self {
        Self::new("tool", content)
    }

    fn to_value(&self) -> Value {
        if let Some(parts) = &self.parts {
            json!({ "role": self.role, "content": parts })
        } else {
            json!({ "role": self.role, "content": self.content })
        }
    }
}

/// High-level chat completion request for [`Siphon::chat`] and [`Siphon::chat_stream`].
#[derive(Clone, Debug)]
pub struct ChatRequest {
    /// Conversation history in OpenAI message order.
    pub messages: Vec<ChatMessage>,
    /// Optional OpenAI function/tool declarations (JSON objects).
    pub tools: Vec<Value>,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Optional explicit sampling parameters (falls back to checkpoint `generation_config.json`).
    pub sampling: Option<SamplingParams>,
    /// Reasoning effort / thinking toggle (defaults to [`Thinking::Effort`] with [`DEFAULT_EFFORT`]).
    pub thinking: Thinking,
    /// Optional stop strings that truncate visible content when matched.
    pub stop: Vec<String>,
    /// When `true`, do not stop on end-of-turn special tokens.
    pub ignore_eos: bool,
}

impl ChatRequest {
    /// Creates a single-turn user chat request with sensible defaults.
    #[must_use]
    pub fn user(prompt: impl Into<String>) -> Self {
        Self::from_messages(vec![ChatMessage::user(prompt)])
    }

    /// Creates a chat request from a list of messages.
    #[must_use]
    pub fn from_messages(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            tools: Vec::new(),
            max_tokens: 512,
            sampling: None,
            thinking: Thinking::Effort(DEFAULT_EFFORT),
            stop: Vec::new(),
            ignore_eos: false,
        }
    }

    /// Prepends a system prompt.
    #[must_use]
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.messages.insert(0, ChatMessage::system(system));
        self
    }

    /// Sets the maximum number of generated tokens.
    #[must_use]
    pub const fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets explicit sampling parameters.
    #[must_use]
    pub const fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// Sets greedy decoding (`temperature = 0.0`).
    #[must_use]
    pub const fn with_greedy(mut self) -> Self {
        self.sampling = Some(SamplingParams::GREEDY);
        self
    }

    /// Sets the thinking mode / reasoning effort.
    #[must_use]
    pub const fn with_thinking(mut self, thinking: Thinking) -> Self {
        self.thinking = thinking;
        self
    }

    /// Sets stop strings.
    #[must_use]
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    /// Sets OpenAI-format tool definitions.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<Value>) -> Self {
        self.tools = tools;
        self
    }
}

/// Completed chat response returned by [`Siphon::chat`] and [`Siphon::chat_stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatResponse {
    /// Visible assistant text output.
    pub content: String,
    /// Parsed reasoning / thinking text (for thinking models such as Inkling 2, Qwen 3/4, DeepSeek R1).
    pub reasoning: String,
    /// Structured tool calls emitted by the model.
    pub tool_calls: Vec<ToolCall>,
    /// Why generation stopped.
    pub finish: Finish,
    /// Stop string that truncated generation, if any.
    pub matched_stop: Option<String>,
    /// Number of rendered prompt tokens.
    pub prompt_tokens: usize,
    /// Number of generated tokens received from the engine.
    pub completion_tokens: usize,
    /// Number of generated tokens inside thinking blocks.
    pub reasoning_tokens: usize,
}

/// High-level local inference handle wrapping a loaded [`Vocab`] and [`Engine`].
pub struct Siphon {
    model_name: String,
    vocab: Vocab,
    engine: Engine,
    sampling_defaults: SamplingDefaults,
}

impl Siphon {
    /// Loads a checkpoint directory using the native GPU backend (CUDA on Linux/Windows, MLX on
    /// Apple Silicon), auto-detecting `ModelConfig`, `ChatProtocol`, and `generation_config.json`.
    pub fn load(model_dir: impl AsRef<Path>, options: &EngineOptions) -> anyhow::Result<Self> {
        let dir = model_dir.as_ref();
        let model_config = ModelConfig::load(dir)?;
        let mut vocab = Vocab::load(dir)?;
        if let Some(vision_opts) = &options.vision {
            vocab.set_vision(Some(crate::serve::load_vision(
                dir,
                model_config.arch(),
                vision_opts.max_pixels,
                crate::serve::vision::DEFAULT_MAX_IMAGES,
                crate::serve::vision::DEFAULT_MAX_VIDEO_FRAMES,
                crate::serve::vision::DEFAULT_MAX_VIDEO_PIXELS,
            )?));
        }
        let sampling_defaults = SamplingDefaults::load(dir)?;
        let model_name = model_config.default_model_name(dir);
        let warmup = if cfg!(any(target_os = "linux", target_os = "windows")) {
            vocab
                .render(
                    &[json!({
                        "role": "user",
                        "content": "Explain, step by step, how a hash map handles collisions, and compare separate chaining with open addressing in terms of memory use, cache behaviour and worst-case lookup time."
                    })],
                    &[],
                    DEFAULT_EFFORT,
                )
                .map_err(|e| anyhow::anyhow!("rendering warmup prompt: {e}"))?
        } else {
            Vec::new()
        };
        let engine = engine::start(options, vocab.stop_ids(), warmup, Vec::new())?;
        Ok(Self {
            model_name,
            vocab,
            engine,
            sampling_defaults,
        })
    }

    /// Wraps any custom [`BatchModel`] implementation in Siphon's continuous-batching engine
    /// and chat/tool-parsing layer. Works on all platforms (including unit tests and custom
    /// CUDA/Metal/CPU backends).
    pub fn from_batch_model<B>(
        model_name: impl Into<String>,
        vocab: Vocab,
        model: B,
        capacity: usize,
        streams: usize,
    ) -> anyhow::Result<Self>
    where
        B: BatchModel + Send + 'static,
    {
        let model_name = model_name.into();
        let stop = vocab.stop_ids();
        let engine = engine::start_batch_model(&model_name, streams.max(4), stop, move || {
            Ok((model, capacity, streams.max(1)))
        })?;
        Ok(Self {
            model_name,
            vocab,
            engine,
            sampling_defaults: SamplingDefaults::default(),
        })
    }

    /// Wraps an already-started [`Engine`] and [`Vocab`].
    #[must_use]
    pub fn from_engine(
        model_name: impl Into<String>,
        vocab: Vocab,
        engine: Engine,
        sampling_defaults: SamplingDefaults,
    ) -> Self {
        Self {
            model_name: model_name.into(),
            vocab,
            engine,
            sampling_defaults,
        }
    }

    /// Model name reported for this runtime.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Tokenizer and detected chat protocol.
    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Underlying engine handle for advanced job submission or metrics.
    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Maximum combined prompt + generation context length supported by the loaded engine.
    #[must_use]
    pub fn max_context(&self) -> usize {
        self.engine.max_context()
    }

    /// Runs a chat completion to completion and returns the parsed [`ChatResponse`].
    pub fn chat(&self, request: &ChatRequest) -> anyhow::Result<ChatResponse> {
        self.chat_stream(request, |_| ControlFlow::Continue(()))
    }

    /// Runs a chat completion, invoking `on_delta` with incremental parsed [`Delta`] updates
    /// (`content`, `reasoning`, `tool_calls`, `tool_parts`) as tokens arrive. Returning
    /// `ControlFlow::Break(())` stops generation early.
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates prompt rendering, job submission, incremental parsing, stop-string filtering, and final flush"
    )]
    pub fn chat_stream(
        &self,
        request: &ChatRequest,
        mut on_delta: impl FnMut(&Delta) -> ControlFlow<()>,
    ) -> anyhow::Result<ChatResponse> {
        let raw_messages: Vec<Value> = request.messages.iter().map(ChatMessage::to_value).collect();
        let ending =
            request
                .thinking
                .ending_for(self.vocab.protocol, Ending::Generate, &request.tools);
        let rendered = self
            .vocab
            .render_prompt(
                &raw_messages,
                &request.tools,
                request.thinking.effort(),
                &ending,
            )
            .map_err(|e| anyhow::anyhow!("invalid chat request: {e}"))?;
        let prompt_tokens = rendered.ids.len();
        ensure!(
            prompt_tokens < self.engine.max_context(),
            "prompt ({prompt_tokens} tokens) exceeds engine max_context ({})",
            self.engine.max_context()
        );

        let max_tokens = request
            .max_tokens
            .min(self.engine.max_context().saturating_sub(prompt_tokens));
        let sampling = request
            .sampling
            .unwrap_or_else(|| self.default_sampling_params());

        let (tx, mut rx) = unbounded_channel();
        let mut job = Job::new(
            rendered.ids,
            max_tokens,
            request.ignore_eos,
            sampling,
            tx,
            Arc::from(self.model_name.as_str()),
        );
        if !rendered.images.is_empty() {
            let key = self
                .vocab
                .vision()
                .and_then(|v| v.cache_key(&job.prompt, &rendered.images));
            job = job.with_images(Arc::from(rendered.images), key);
        }
        self.engine
            .submit(vec![job])
            .map_err(|r| anyhow::anyhow!("engine refused job: {}", r.label()))?;

        let non_empty_stops: Vec<String> = request
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let mut stops = Stops::new(non_empty_stops);
        let mut parser = Parser::new(&self.vocab, &ending);
        let mut delta = Delta::default();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut completion_tokens = 0usize;
        let mut finish = Finish::Length;
        let mut stopped_early = false;

        while let Some(event) = recv_event(&mut rx) {
            match event {
                Event::Started | Event::Cached(_) | Event::Round | Event::Images(_) => {}
                Event::SmallTokens(buf, n) => {
                    let ids = &buf[..usize::from(n)];
                    completion_tokens += ids.len();
                    delta.clear();
                    parser.push_into(&self.vocab, ids, &mut delta);
                    if !stops.is_empty() {
                        stops.filter(&mut delta.content);
                    }
                    content.push_str(&delta.content);
                    reasoning.push_str(&delta.reasoning);
                    tool_calls.extend(delta.tool_calls.iter().cloned());
                    if on_delta(&delta).is_break() || stops.matched().is_some() {
                        finish = Finish::Stop;
                        stopped_early = true;
                        break;
                    }
                }
                Event::Tokens(ids) => {
                    completion_tokens += ids.len();
                    delta.clear();
                    parser.push_into(&self.vocab, &ids, &mut delta);
                    if !stops.is_empty() {
                        stops.filter(&mut delta.content);
                    }
                    content.push_str(&delta.content);
                    reasoning.push_str(&delta.reasoning);
                    tool_calls.extend(delta.tool_calls.iter().cloned());
                    if on_delta(&delta).is_break() || stops.matched().is_some() {
                        finish = Finish::Stop;
                        stopped_early = true;
                        break;
                    }
                }
                Event::Done(f) => {
                    finish = f;
                    break;
                }
                Event::Failed(err) => bail!("generation failed: {err}"),
            }
        }
        drop(rx);

        if !stopped_early {
            delta.clear();
            parser.finish_into(&self.vocab, &mut delta);
            if !stops.is_empty() {
                stops.filter(&mut delta.content);
                if stops.matched().is_none() {
                    delta.content.push_str(&stops.flush());
                } else {
                    finish = Finish::Stop;
                }
            }
            if !delta.content.is_empty()
                || !delta.reasoning.is_empty()
                || !delta.tool_calls.is_empty()
                || !delta.tool_parts.is_empty()
            {
                content.push_str(&delta.content);
                reasoning.push_str(&delta.reasoning);
                tool_calls.extend(delta.tool_calls.iter().cloned());
                let _ = on_delta(&delta);
            }
        }

        Ok(ChatResponse {
            content,
            reasoning,
            tool_calls,
            finish,
            matched_stop: stops.matched().map(str::to_owned),
            prompt_tokens,
            completion_tokens,
            reasoning_tokens: parser.reasoning_tokens(),
        })
    }

    /// Generates raw token IDs from `prompt`, streaming chunks to `on_tokens`.
    pub fn generate_tokens(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        sampling: SamplingParams,
        ignore_eos: bool,
        mut on_tokens: impl FnMut(&[u32]) -> ControlFlow<()>,
    ) -> anyhow::Result<Finish> {
        let (tx, mut rx) = unbounded_channel();
        let job = Job::new(
            prompt.to_vec(),
            max_tokens,
            ignore_eos,
            sampling,
            tx,
            Arc::from(self.model_name.as_str()),
        );
        self.engine
            .submit(vec![job])
            .map_err(|r| anyhow::anyhow!("engine refused job: {}", r.label()))?;
        while let Some(event) = recv_event(&mut rx) {
            match event {
                Event::Started | Event::Cached(_) | Event::Round | Event::Images(_) => {}
                Event::SmallTokens(buf, n) => {
                    if on_tokens(&buf[..usize::from(n)]).is_break() {
                        return Ok(Finish::Stop);
                    }
                }
                Event::Tokens(ids) => {
                    if on_tokens(&ids).is_break() {
                        return Ok(Finish::Stop);
                    }
                }
                Event::Done(f) => return Ok(f),
                Event::Failed(err) => bail!("generation failed: {err}"),
            }
        }
        Ok(Finish::Stop)
    }

    /// Drains and stops the underlying engine thread cleanly, returning its shutdown summary.
    #[must_use]
    pub fn stop(self) -> String {
        self.engine.drain();
        self.engine.stop()
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "generation_config defaults are validated small floats/ints"
    )]
    fn default_sampling_params(&self) -> SamplingParams {
        let d = self.sampling_defaults;
        SamplingParams {
            temperature: d.temperature as f32,
            top_k: d.top_k.max(0) as u32,
            top_p: d.top_p as f32,
            min_p: d.min_p as f32,
            seed: 0,
        }
    }
}

/// Loads `Vocab` and `ModelConfig` together for offline prompt rendering or inspection.
pub fn load_vocab_and_config(model_dir: impl AsRef<Path>) -> anyhow::Result<(Vocab, ModelConfig)> {
    let dir = model_dir.as_ref();
    let config =
        ModelConfig::load(dir).with_context(|| format!("loading config from {}", dir.display()))?;
    let vocab =
        Vocab::load(dir).with_context(|| format!("loading vocab from {}", dir.display()))?;
    Ok((vocab, config))
}

/// Receives the next engine event synchronously, safely handling calls from inside a
/// multi-threaded Tokio runtime without panicking.
fn recv_event(rx: &mut tokio::sync::mpsc::UnboundedReceiver<Event>) -> Option<Event> {
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::block_in_place(|| rx.blocking_recv())
    } else {
        rx.blocking_recv()
    }
}
