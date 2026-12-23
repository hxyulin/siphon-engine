//! Tier 2 Real CLI & HTTP End-to-End Test Suite (`< 5s`, zero multi-GB checkpoints).
//!
//! Writes a tiny valid HuggingFace-format checkpoint (`config.json`, `model.safetensors`,
//! `tokenizer.json`) into a temporary directory and executes the real compiled `siphon` binary:
//! - `siphon bench <dir> --backend cpu --steps 8`
//! - `siphon serve <dir> --backend cpu --host 127.0.0.1 --port <free_port>` with pure-std
//!   `TcpStream` HTTP verification of `/health`, `/v1/models`, non-streaming
//!   `/v1/chat/completions`, and streaming SSE `/v1/chat/completions`.

use std::{
    fs,
    io::{Read as _, Write as _},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let round = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    ((round >> 16) as u16).to_le_bytes()
}

fn bf16_vec(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_le(v));
    }
    out
}

fn rand_bf16(rng: &mut Rng, n: usize, scale: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| rng.next_f32(scale)).collect();
    bf16_vec(&vals)
}

fn rand_norm_bf16(rng: &mut Rng, n: usize) -> Vec<u8> {
    let vals: Vec<f32> = (0..n).map(|_| 1.0 + rng.next_f32(0.1)).collect();
    bf16_vec(&vals)
}

/// Writes a tiny valid 2-layer Qwen 3 HuggingFace checkpoint (`config.json`, `model.safetensors`,
/// `tokenizer.json`) into `dir`.
#[expect(
    clippy::too_many_lines,
    reason = "constructs complete tiny HF checkpoint (config.json, tokenizer.json, model.safetensors)"
)]
fn write_tiny_hf_checkpoint(dir: &Path) {
    let h = 64usize;
    let inter = 128usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let head_dim = 32usize;
    let q_w = n_q * head_dim;
    let kv_w = n_kv * head_dim;
    let vocab = 64usize;
    let n_layers = 2usize;

    let cfg = json!({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
        "eos_token_id": 57
    });
    fs::write(dir.join("config.json"), cfg.to_string()).expect("write config.json");

    // Minimal valid HuggingFace `tokenizer.json` (WordLevel + ChatML special tokens, IDs < 64).
    let mut vocab_map = serde_json::Map::new();
    let base_words = [
        "<unk>",
        "system",
        "user",
        "assistant",
        "Hello",
        "world",
        "What",
        "is",
        "2",
        "+",
        "?",
        "Answer",
        "concisely.",
        "4",
        "yes",
        "no",
        "rust",
        "siphon",
        "laminar",
        "ok",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "hello",
        "hi",
        "test",
        "pass",
        "fast",
        "tiny",
        "model",
        "cpu",
        "serve",
        "bench",
        "chat",
        "stream",
        "done",
        "token",
        "cache",
        "prefix",
        "batch",
        "slot",
        "step",
        "check",
        "ready",
        "good",
        "great",
    ];
    for (idx, word) in base_words.iter().enumerate() {
        vocab_map.insert((*word).to_owned(), json!(idx));
    }
    let tok_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 57, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 58, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 59, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 60, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 61, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 62, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 63, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": vocab_map
        }
    });
    fs::write(dir.join("tokenizer.json"), tok_json.to_string()).expect("write tokenizer.json");

    let mut rng = Rng(0xE2E0_C110_5E7E_2026);
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        tensors.push((name, shape, data));
    };

    push(
        "model.embed_tokens.weight".to_owned(),
        vec![vocab, h],
        rand_bf16(&mut rng, vocab * h, 0.4),
    );
    let s_h = 0.3 / (h as f32).sqrt();
    let s_q = 0.3 / (q_w as f32).sqrt();
    let s_i = 0.3 / (inter as f32).sqrt();
    for l in 0..n_layers {
        let p = format!("model.layers.{l}.");
        push(
            format!("{p}input_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h),
        );
        push(
            format!("{p}post_attention_layernorm.weight"),
            vec![h],
            rand_norm_bf16(&mut rng, h),
        );
        push(
            format!("{p}self_attn.q_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim),
        );
        push(
            format!("{p}self_attn.k_norm.weight"),
            vec![head_dim],
            rand_norm_bf16(&mut rng, head_dim),
        );
        push(
            format!("{p}self_attn.q_proj.weight"),
            vec![q_w, h],
            rand_bf16(&mut rng, q_w * h, s_h),
        );
        push(
            format!("{p}self_attn.k_proj.weight"),
            vec![kv_w, h],
            rand_bf16(&mut rng, kv_w * h, s_h),
        );
        push(
            format!("{p}self_attn.v_proj.weight"),
            vec![kv_w, h],
            rand_bf16(&mut rng, kv_w * h, s_h),
        );
        push(
            format!("{p}self_attn.o_proj.weight"),
            vec![h, q_w],
            rand_bf16(&mut rng, h * q_w, s_q),
        );
        push(
            format!("{p}mlp.gate_proj.weight"),
            vec![inter, h],
            rand_bf16(&mut rng, inter * h, s_h),
        );
        push(
            format!("{p}mlp.up_proj.weight"),
            vec![inter, h],
            rand_bf16(&mut rng, inter * h, s_h),
        );
        push(
            format!("{p}mlp.down_proj.weight"),
            vec![h, inter],
            rand_bf16(&mut rng, h * inter, s_i),
        );
    }
    push(
        "model.norm.weight".to_owned(),
        vec![h],
        rand_norm_bf16(&mut rng, h),
    );

    // Slightly damp special-token rows (`57..64`) in `lm_head` so greedy decode reliably emits
    // normal vocabulary tokens rather than terminating on token 0 with EOS.
    let mut lm_head_vals = Vec::with_capacity(vocab * h);
    for row in 0..vocab {
        let row_scale = if row >= 57 {
            0.01
        } else {
            0.6 / (h as f32).sqrt()
        };
        for _ in 0..h {
            lm_head_vals.push(rng.next_f32(row_scale));
        }
    }
    push(
        "lm_head.weight".to_owned(),
        vec![vocab, h],
        bf16_vec(&lm_head_vals),
    );

    // Pure-std safetensors writer (`u64` header len + UTF-8 JSON header + raw BF16 payload).
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, data) in &tensors {
        let start = payload.len();
        payload.extend_from_slice(data);
        let end = payload.len();
        header.insert(
            name.clone(),
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = Value::Object(header).to_string().into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    fs::write(dir.join("model.safetensors"), out).expect("write model.safetensors");
}

/// RAII child-process guard so `siphon serve` is always killed and reaped, even on panic.
struct ServerGuard(Option<Child>);

impl ServerGuard {
    fn try_wait(&mut self) -> Option<std::process::ExitStatus> {
        self.0.as_mut().and_then(|c| c.try_wait().ok().flatten())
    }

    fn shutdown(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct HttpResponse {
    status: u16,
    headers: String,
    body: String,
}

fn decode_chunked(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_line, after_size)) = rest.split_once("\r\n") {
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(len) = usize::from_str_radix(hex, 16) else {
            break;
        };
        if len == 0 {
            break;
        }
        if after_size.len() < len {
            out.push_str(after_size);
            break;
        }
        out.push_str(&after_size[..len]);
        rest = after_size[len..]
            .strip_prefix("\r\n")
            .unwrap_or(&after_size[len..]);
    }
    out
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::io::Result<HttpResponse> {
    let mut stream = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().expect("valid addr"),
        Duration::from_secs(2),
    )?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, raw_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "malformed HTTP"))?;
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    let headers_lower = head.to_ascii_lowercase();
    let body = if headers_lower.contains("transfer-encoding: chunked") {
        decode_chunked(raw_body)
    } else {
        raw_body.to_owned()
    };
    Ok(HttpResponse {
        status,
        headers: headers_lower,
        body,
    })
}

fn pick_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

#[test]
fn cli_bench_cpu_tiny_checkpoint() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_tiny_hf_checkpoint(dir.path());

    let output = Command::new(env!("CARGO_BIN_EXE_siphon"))
        .args([
            "bench",
            dir.path().to_str().expect("utf-8 path"),
            "--backend",
            "cpu",
            "--steps",
            "8",
            "--capacity",
            "256",
        ])
        .output()
        .expect("spawn siphon bench");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "siphon bench failed (status={:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );
    assert!(
        stdout.contains("tok/s") && stdout.contains("Model:"),
        "expected non-empty throughput output from siphon bench, got:\n{stdout}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "full live HTTP E2E test covering startup polling, /v1/models, non-stream chat, and SSE streaming"
)]
fn cli_serve_cpu_http_models_and_chat_completions() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_tiny_hf_checkpoint(dir.path());
    let port = pick_free_port();
    let model_name = "tiny-qwen3-e2e";

    let child = Command::new(env!("CARGO_BIN_EXE_siphon"))
        .args([
            "serve",
            dir.path().to_str().expect("utf-8 path"),
            "--backend",
            "cpu",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--context",
            "256",
            "--streams",
            "2",
            "--name",
            model_name,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn siphon serve");
    let mut server = ServerGuard(Some(child));

    // Poll `/health` until ready (up to 15s), failing early if the server process exits.
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(status) = server.try_wait() {
            let mut err = String::new();
            if let Some(mut child) = server.0.take()
                && let Some(mut stderr) = child.stderr.take()
            {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("siphon serve exited prematurely ({status}):\n{err}");
        }
        if let Ok(resp) = http_request(port, "GET", "/health", None)
            && resp.status == 200
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for siphon serve on 127.0.0.1:{port}"
        );
        thread::sleep(Duration::from_millis(50));
    }

    // 1. `GET /v1/models` returns 200 JSON containing the served model.
    let models_resp = http_request(port, "GET", "/v1/models", None).expect("GET /v1/models");
    assert_eq!(models_resp.status, 200, "models body: {}", models_resp.body);
    let models_json: Value =
        serde_json::from_str(&models_resp.body).expect("parse /v1/models JSON");
    let model_ids: Vec<&str> = models_json["data"]
        .as_array()
        .expect("/v1/models data array")
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(
        model_ids.contains(&model_name),
        "expected {model_name:?} in /v1/models: {models_json}"
    );

    // 2. Non-streaming `POST /v1/chat/completions` (`stream: false`, `max_tokens: 6`, `temperature: 0`).
    let req_non_stream = json!({
        "model": model_name,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 6,
        "temperature": 0,
        "stream": false
    })
    .to_string();
    let chat_resp = http_request(port, "POST", "/v1/chat/completions", Some(&req_non_stream))
        .expect("POST /v1/chat/completions non-stream");
    assert_eq!(chat_resp.status, 200, "chat body: {}", chat_resp.body);
    let chat_json: Value = serde_json::from_str(&chat_resp.body).expect("parse chat JSON");
    assert!(
        chat_json["choices"][0]["message"]["content"].is_string(),
        "expected choices[0].message.content string, got: {chat_json}"
    );
    let prompt_tokens = chat_json["usage"]["prompt_tokens"]
        .as_u64()
        .expect("usage.prompt_tokens");
    let completion_tokens = chat_json["usage"]["completion_tokens"]
        .as_u64()
        .expect("usage.completion_tokens");
    let total_tokens = chat_json["usage"]["total_tokens"]
        .as_u64()
        .expect("usage.total_tokens");
    assert!(prompt_tokens > 0, "expected prompt_tokens > 0: {chat_json}");
    assert!(
        (1..=6).contains(&completion_tokens),
        "expected 1..=6 completion_tokens: {chat_json}"
    );
    assert_eq!(total_tokens, prompt_tokens + completion_tokens);

    // 3. Streaming `POST /v1/chat/completions` (`stream: true`, `max_tokens: 6`, `temperature: 0`).
    let req_stream = json!({
        "model": model_name,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 6,
        "temperature": 0,
        "stream": true
    })
    .to_string();
    let sse_resp = http_request(port, "POST", "/v1/chat/completions", Some(&req_stream))
        .expect("POST /v1/chat/completions stream");
    assert_eq!(sse_resp.status, 200, "sse body: {}", sse_resp.body);
    assert!(
        sse_resp.headers.contains("text/event-stream"),
        "expected text/event-stream header, got:\n{}",
        sse_resp.headers
    );
    let data_lines: Vec<&str> = sse_resp
        .body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert!(
        data_lines.len() >= 2,
        "expected SSE data chunks + [DONE], got:\n{}",
        sse_resp.body
    );
    assert_eq!(
        data_lines.last().copied(),
        Some("[DONE]"),
        "expected SSE stream to end with `data: [DONE]`, got:\n{}",
        sse_resp.body
    );
    let first_chunk: Value =
        serde_json::from_str(data_lines[0]).expect("parse first SSE JSON chunk");
    assert!(
        first_chunk["choices"].is_array(),
        "expected choices array in SSE chunk: {first_chunk}"
    );

    server.shutdown();
}
