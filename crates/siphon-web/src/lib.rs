//! **siphon-web** — Siphon browser (`wasm32-unknown-unknown`) + portable WebGPU/WebGL2 LLM
//! inference engine powered by [`siphon`] (`SamplingParams`, `prefix_hash`, `BackendKind`) and
//! [`laminar_core`] portable WGSL 1.0 / GLSL ES 3.00 shaders.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::single_match_else,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::manual_let_else,
    clippy::needless_pass_by_value,
    clippy::default_trait_access,
    clippy::explicit_iter_loop,
    clippy::unnecessary_cast,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]

pub mod cpu_backend;
pub mod manifest;
pub mod tokenizer;
#[cfg(target_arch = "wasm32")]
pub mod webgl_backend;
pub mod wgpu_backend;

use cpu_backend::CpuBackend;
#[cfg(target_arch = "wasm32")]
use manifest::Manifest;
use siphon::{BackendKind, SamplingParams, prefix_hash::prefix_hash};
#[cfg(target_arch = "wasm32")]
use tokenizer::{BpeTokenizer, ChatMessage};
use wgpu_backend::WgpuBackend;

/// Active browser/portable execution backend owned by [`SiphonWebEngine`].
pub enum ActiveBackend {
    /// Portable WebGPU (`wgpu` + Laminar WGSL 1.0 compute shaders).
    Wgpu(WgpuBackend),
    /// WebGL2 fragment-shader fallback (`Laminar` GLSL ES 3.00).
    #[cfg(target_arch = "wasm32")]
    WebGl2(webgl_backend::WebGl2Backend),
    /// Portable Rust CPU fallback.
    Cpu(CpuBackend),
}

impl ActiveBackend {
    /// Returns Siphon's canonical [`BackendKind`] for this active backend.
    #[must_use]
    pub const fn kind(&self) -> BackendKind {
        match self {
            Self::Wgpu(_) => BackendKind::Wgpu,
            #[cfg(target_arch = "wasm32")]
            Self::WebGl2(_) => BackendKind::Wgpu,
            Self::Cpu(_) => BackendKind::Cpu,
        }
    }
}

/// Prefix KV cache tracker powered by [`siphon::prefix_hash`].
#[derive(Debug, Default)]
pub struct PrefixKvTracker {
    tokens: Vec<u32>,
    hash: u64,
}

impl PrefixKvTracker {
    /// Clears cached prefix token history.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.hash = 0;
    }

    /// Computes longest common prefix length (`<= max_keep` and `<= live_pos`) between cached KV
    /// tokens and `prompt`, returning how many KV positions can be reused directly.
    #[must_use]
    pub fn longest_common_prefix(&self, prompt: &[u32], live_pos: usize) -> usize {
        let max_keep = prompt
            .len()
            .saturating_sub(1)
            .min(live_pos)
            .min(self.tokens.len());
        if max_keep == 0 {
            return 0;
        }
        // Fast O(1) hash check when entire cached sequence matches the prefix!
        if max_keep == self.tokens.len()
            && prefix_hash(&prompt[..max_keep]) == self.hash
            && prompt[..max_keep] == self.tokens[..max_keep]
        {
            return max_keep;
        }
        let mut lcp = 0usize;
        while lcp < max_keep && self.tokens[lcp] == prompt[lcp] {
            lcp += 1;
        }
        lcp
    }

    /// Updates the tracker to match the exact token sequence resident in KV cache (`0..live_pos`).
    pub fn set_resident(&mut self, tokens: &[u32], live_pos: usize) {
        let len = tokens.len().min(live_pos);
        self.tokens.clear();
        self.tokens.extend_from_slice(&tokens[..len]);
        self.hash = prefix_hash(&self.tokens);
    }

    /// Returns the 64-bit Siphon prefix hash of currently resident KV tokens.
    #[must_use]
    pub const fn hash(&self) -> u64 {
        self.hash
    }
}

/// Samples a next token ID from `logits` using Siphon's [`SamplingParams`]
/// (`temperature`, `top_k`, `top_p`, `min_p`, deterministic SplitMix64 `seed`).
pub fn sample_logits(logits: &[f32], params: SamplingParams) -> u32 {
    if params.is_greedy() || params.temperature <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_t = 1.0 / params.temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    let k = if params.top_k == 0 {
        pairs.len()
    } else {
        (params.top_k as usize).clamp(1, pairs.len())
    };
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (idx, v) in pairs {
        let p = (v - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }

    // Apply min_p filter relative to top-1 probability
    if params.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|&(_, p)| p >= thresh);
        if probs.is_empty() {
            return 0;
        }
        sum = probs.iter().map(|(_, p)| *p).sum();
    }

    let mut cum = 0.0_f32;
    let mut keep = probs.len();
    for (i, (_, p)) in probs.iter().enumerate() {
        cum += *p / sum;
        if cum >= params.top_p && i > 0 {
            keep = i + 1;
            break;
        }
    }
    probs.truncate(keep);
    let kept_sum: f32 = probs.iter().map(|(_, p)| *p).sum();

    // Deterministic SplitMix64 draw matching Siphon host sampling
    let mut z = params.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let u = ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64));
    let mut r = (u as f32) * kept_sum;
    for (idx, p) in &probs {
        r -= *p;
        if r <= 0.0 {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use wasm_bindgen::prelude::*;

    /// Browser WASM inference engine exposed to JavaScript (`Siphon` + `Laminar` WebGPU/WebGL2).
    #[wasm_bindgen]
    pub struct SiphonWebEngine {
        backend: ActiveBackend,
        tokenizer: BpeTokenizer,
        prefix_kv: PrefixKvTracker,
        backend_label: String,
    }

    #[wasm_bindgen]
    impl SiphonWebEngine {
        #[wasm_bindgen]
        pub async fn create(
            manifest_json: &str,
            tokenizer_json: &str,
            shard0: Vec<u8>,
            shard1: Vec<u8>,
            shard2: Vec<u8>,
            shard3: Vec<u8>,
            preferred_backend: &str,
            max_seq: usize,
        ) -> Result<SiphonWebEngine, JsValue> {
            console_error_panic_hook::set_once();

            let manifest: Manifest = serde_json::from_str(manifest_json)
                .map_err(|e| JsValue::from_str(&format!("manifest parse error: {e}")))?;
            let tokenizer =
                BpeTokenizer::from_json(tokenizer_json).map_err(|e| JsValue::from_str(&e))?;
            let shards = vec![shard0, shard1, shard2, shard3];
            let pref = preferred_backend.trim().to_ascii_lowercase();

            if pref == "auto" || pref == "webgpu" || pref == "wgpu" {
                match WgpuBackend::new(manifest.clone(), &shards, max_seq).await {
                    Ok(gpu) => {
                        let label = format!("Siphon · WebGPU ({})", gpu.adapter_name);
                        return Ok(Self {
                            backend: ActiveBackend::Wgpu(gpu),
                            tokenizer,
                            prefix_kv: PrefixKvTracker::default(),
                            backend_label: label,
                        });
                    }
                    Err(e) if pref == "webgpu" || pref == "wgpu" => {
                        return Err(JsValue::from_str(&format!("WebGPU init failed: {e}")));
                    }
                    Err(e) => {
                        web_sys::console::warn_1(&JsValue::from_str(&format!(
                            "[siphon-web] WebGPU unavailable ({e}), trying WebGL2..."
                        )));
                    }
                }
            }

            if pref == "auto" || pref == "webgl2" {
                match webgl_backend::WebGl2Backend::new(manifest.clone(), &shards, max_seq) {
                    Ok(gl) => {
                        let label = format!("Siphon · {}", gl.adapter_name);
                        return Ok(Self {
                            backend: ActiveBackend::WebGl2(gl),
                            tokenizer,
                            prefix_kv: PrefixKvTracker::default(),
                            backend_label: label,
                        });
                    }
                    Err(e) if pref == "webgl2" => {
                        return Err(JsValue::from_str(&format!("WebGL2 init failed: {e}")));
                    }
                    Err(e) => {
                        web_sys::console::warn_1(&JsValue::from_str(&format!(
                            "[siphon-web] WebGL2 unavailable ({e}), falling back to Rust WASM CPU..."
                        )));
                    }
                }
            }

            let cpu =
                CpuBackend::new(manifest, shards, max_seq).map_err(|e| JsValue::from_str(&e))?;
            Ok(Self {
                backend: ActiveBackend::Cpu(cpu),
                tokenizer,
                prefix_kv: PrefixKvTracker::default(),
                backend_label: "Siphon · Rust WASM CPU (Q4_0 / Q8_0)".to_owned(),
            })
        }

        #[wasm_bindgen]
        pub fn backend_name(&self) -> String {
            self.backend_label.clone()
        }

        #[wasm_bindgen]
        pub fn backend_kind(&self) -> String {
            self.backend.kind().label().to_owned()
        }

        #[wasm_bindgen]
        pub fn reset(&mut self) {
            self.prefix_kv.clear();
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b.reset(),
                ActiveBackend::WebGl2(b) => b.reset(),
                ActiveBackend::Cpu(b) => b.reset(),
            }
        }

        #[wasm_bindgen]
        pub fn pos(&self) -> usize {
            match &self.backend {
                ActiveBackend::Wgpu(b) => b.pos(),
                ActiveBackend::WebGl2(b) => b.pos(),
                ActiveBackend::Cpu(b) => b.pos(),
            }
        }

        #[wasm_bindgen]
        pub fn rewind_pos(&mut self, n: usize) {
            if let ActiveBackend::Wgpu(b) = &mut self.backend {
                b.rewind_pos(n);
            }
        }

        #[wasm_bindgen]
        pub fn truncate_pos(&mut self, new_pos: usize) {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b.truncate_pos(new_pos),
                ActiveBackend::WebGl2(b) => b.truncate_pos(new_pos),
                ActiveBackend::Cpu(b) => b.truncate_pos(new_pos),
            }
        }

        /// Plans prefix KV cache reuse via `siphon::prefix_hash`, truncates KV cache to the
        /// longest common prefix `lcp`, and returns `lcp` so the caller prefills only `prompt[lcp..]`.
        #[wasm_bindgen]
        pub fn prepare_prefix_reuse(&mut self, prompt_ids: &[u32]) -> usize {
            let lcp = self.prefix_kv.longest_common_prefix(prompt_ids, self.pos());
            self.truncate_pos(lcp);
            lcp
        }

        /// Records the exact resident token sequence (`prompt + generated`) in Siphon's prefix tracker.
        #[wasm_bindgen]
        pub fn commit_prefix_tokens(&mut self, resident_ids: &[u32]) {
            let live = self.pos();
            self.prefix_kv.set_resident(resident_ids, live);
        }

        #[wasm_bindgen]
        pub fn encode_chat_prompt(
            &self,
            messages_json: &str,
            max_prompt_len: usize,
        ) -> Result<Vec<u32>, JsValue> {
            let msgs: Vec<ChatMessage> = serde_json::from_str(messages_json)
                .map_err(|e| JsValue::from_str(&format!("messages JSON error: {e}")))?;
            Ok(self.tokenizer.encode_chat_prompt(&msgs, max_prompt_len))
        }

        #[wasm_bindgen]
        pub fn decode_tokens(&self, ids: &[u32]) -> String {
            self.tokenizer.decode_tokens(ids)
        }

        #[wasm_bindgen]
        pub fn stop_token_ids(&self) -> Vec<u32> {
            vec![self.tokenizer.turn_end_id, self.tokenizer.eos_id]
        }

        #[wasm_bindgen]
        pub async fn prefill_tokens(&mut self, tok_ids: &[u32]) -> Result<(), JsValue> {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    b.prefill_batch(tok_ids)
                        .map_err(|e| JsValue::from_str(&e))?;
                }
                ActiveBackend::WebGl2(b) => {
                    for &tok in tok_ids {
                        b.forward(tok, false).map_err(|e| JsValue::from_str(&e))?;
                    }
                }
                ActiveBackend::Cpu(b) => {
                    for &tok in tok_ids {
                        b.forward(tok, false).map_err(|e| JsValue::from_str(&e))?;
                    }
                }
            }
            Ok(())
        }

        #[wasm_bindgen]
        pub async fn bench_breakdown(&mut self) -> Result<String, JsValue> {
            fn now_ms() -> f64 {
                js_sys::Date::now()
            }
            self.prefix_kv.clear();
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    let (empty_ms, msg) = b
                        .bench_breakdown(now_ms)
                        .await
                        .map_err(|e| JsValue::from_str(&e))?;
                    Ok(format!("{empty_ms:.1}|{msg}"))
                }
                _ => Ok("0.0|diag only available on WebGPU backend".to_owned()),
            }
        }

        #[wasm_bindgen]
        pub async fn step_greedy_chunk(
            &mut self,
            first_tok: u32,
            n_steps: usize,
        ) -> Result<Vec<u32>, JsValue> {
            match &mut self.backend {
                ActiveBackend::Wgpu(b) => b
                    .forward_greedy_chunk(first_tok, n_steps)
                    .await
                    .map_err(|e| JsValue::from_str(&e)),
                _ => {
                    let t = self.step_sample(first_tok, 0.0, 1, 1.0, 0).await?;
                    Ok(vec![t])
                }
            }
        }

        #[wasm_bindgen]
        pub async fn step_sample(
            &mut self,
            tok_id: u32,
            temperature: f32,
            top_k: u32,
            top_p: f32,
            seed: u64,
        ) -> Result<u32, JsValue> {
            let params = SamplingParams {
                temperature,
                top_k,
                top_p,
                min_p: 0.0,
                seed,
            };
            let next_id = match &mut self.backend {
                ActiveBackend::Wgpu(b) => {
                    if params.is_greedy() || temperature <= 1e-5 {
                        b.forward_greedy(tok_id)
                            .await
                            .map_err(|e| JsValue::from_str(&e))?
                    } else {
                        let logits = b
                            .forward(tok_id, true)
                            .await
                            .map_err(|e| JsValue::from_str(&e))?;
                        sample_logits(&logits, params)
                    }
                }
                ActiveBackend::WebGl2(b) => {
                    let logits = b.forward(tok_id, true).map_err(|e| JsValue::from_str(&e))?;
                    sample_logits(logits, params)
                }
                ActiveBackend::Cpu(b) => {
                    let logits = b.forward(tok_id, true).map_err(|e| JsValue::from_str(&e))?;
                    sample_logits(logits, params)
                }
            };
            Ok(next_id)
        }
    }
}
