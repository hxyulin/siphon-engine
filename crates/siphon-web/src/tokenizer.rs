//! Exact 32,768-vocab multi-domain BPE tokenizer in pure Rust (WASM-friendly, zero regex bloat).
//!
//! Implements the exact GPT-4o / Qwen single-digit split pattern from `data/tokenizer.py`
//! plus lowest-rank tiktoken byte-pair merges and agentic chat special-token encoding.

use base64::Engine;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
struct BrowserTokenizerJson {
    #[allow(dead_code)]
    vocab_size: usize,
    special_tokens: HashMap<String, u32>,
    ranks_b64: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct BpeTokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    special_decoder: HashMap<u32, String>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub system_id: u32,
    pub user_id: u32,
    pub assistant_id: u32,
    pub turn_end_id: u32,
    pub think_id: u32,
    pub think_end_id: u32,
}

impl BpeTokenizer {
    pub fn from_json(json_str: &str) -> Result<Self, String> {
        let raw: BrowserTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| format!("tokenizer JSON error: {e}"))?;
        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder = HashMap::with_capacity(raw.ranks_b64.len());
        let mut decoder = Vec::with_capacity(raw.ranks_b64.len());

        for (rank, s) in raw.ranks_b64.iter().enumerate() {
            let bytes = b64
                .decode(s)
                .map_err(|e| format!("base64 decode error at rank {rank}: {e}"))?;
            encoder.insert(bytes.clone(), rank as u32);
            decoder.push(bytes);
        }

        let mut special_decoder = HashMap::with_capacity(raw.special_tokens.len());
        for (tok, &id) in &raw.special_tokens {
            special_decoder.insert(id, tok.clone());
        }

        let get_sp = |name: &str| -> Result<u32, String> {
            raw.special_tokens
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing special token {name}"))
        };

        Ok(Self {
            bos_id: get_sp("<|bos|>")?,
            eos_id: get_sp("<|eos|>")?,
            system_id: get_sp("<|system|>")?,
            user_id: get_sp("<|user|>")?,
            assistant_id: get_sp("<|assistant|>")?,
            turn_end_id: get_sp("<|turn_end|>")?,
            think_id: get_sp("<|think|>")?,
            think_end_id: get_sp("</|think|>")?,
            encoder,
            decoder,
            special_tokens: raw.special_tokens,
            special_decoder,
        })
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.encoder.get(piece) {
            out.push(id);
            return;
        }
        if piece.is_empty() {
            return;
        }
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        while parts.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            for i in 0..(parts.len() - 1) {
                let slice = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.encoder.get(slice) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            if let Some(i) = best_idx {
                parts[i].1 = parts[i + 1].1;
                parts.remove(i + 1);
            } else {
                break;
            }
        }
        for (s, e) in parts {
            if let Some(&id) = self.encoder.get(&piece[s..e]) {
                out.push(id);
            }
        }
    }

    /// Exact pre-tokenizer matching `SPLIT_PATTERN` in `data/tokenizer.py`:
    /// `'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`
    pub fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0;

        while i < len {
            let rest = &text[i..];
            let next_end = match_split_piece(rest);
            let piece = &bytes[i..i + next_end];
            self.bpe_encode_piece(piece, out);
            i += next_end;
        }
    }

    /// Encodes text allowing `<|think|>` and `</|think|>` special tokens.
    pub fn encode_with_think(&self, text: &str, out: &mut Vec<u32>) {
        let mut rem = text;
        while !rem.is_empty() {
            let p_open = rem.find("<|think|>");
            let p_close = rem.find("</|think|>");
            let next = match (p_open, p_close) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        Some((a, "<|think|>", self.think_id))
                    } else {
                        Some((b, "</|think|>", self.think_end_id))
                    }
                }
                (Some(a), None) => Some((a, "<|think|>", self.think_id)),
                (None, Some(b)) => Some((b, "</|think|>", self.think_end_id)),
                (None, None) => None,
            };
            match next {
                Some((pos, tag, id)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rem[..pos], out);
                    }
                    out.push(id);
                    rem = &rem[pos + tag.len()..];
                }
                None => {
                    self.encode_ordinary(rem, out);
                    break;
                }
            }
        }
    }

    /// Exact port of `encode_prompt_for_generation()` in `posttrain/__init__.py`.
    pub fn encode_chat_prompt(&self, messages: &[ChatMessage], max_prompt_len: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(512);
        ids.push(self.bos_id);
        for msg in messages {
            let role = msg.role.trim().to_ascii_lowercase();
            let raw = msg.content.trim();
            if raw.is_empty() {
                continue;
            }
            let (role_id, owned_content);
            let content = match role.as_str() {
                "system" => {
                    role_id = self.system_id;
                    raw
                }
                "user" => {
                    role_id = self.user_id;
                    raw
                }
                "tool" => {
                    role_id = self.user_id;
                    if raw.starts_with("<tool_response>") {
                        raw
                    } else {
                        owned_content = format!("<tool_response>\n{raw}\n</tool_response>");
                        owned_content.as_str()
                    }
                }
                "assistant" => {
                    role_id = self.assistant_id;
                    raw
                }
                _ => continue,
            };
            ids.push(role_id);
            self.encode_with_think(content, &mut ids);
            ids.push(self.turn_end_id);
        }
        ids.push(self.assistant_id);
        if ids.len() > max_prompt_len && max_prompt_len > 1 {
            let tail_start = ids.len() - (max_prompt_len - 1);
            let mut trimmed = Vec::with_capacity(max_prompt_len);
            trimmed.push(self.bos_id);
            trimmed.extend_from_slice(&ids[tail_start..]);
            return trimmed;
        }
        ids
    }

    pub fn decode_tokens(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        let mut out = String::new();
        for &id in ids {
            if let Some(sp) = self.special_decoder.get(&id) {
                if !raw.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&raw));
                    raw.clear();
                }
                out.push_str(sp);
            } else if let Some(bytes) = self.decoder.get(id as usize) {
                raw.extend_from_slice(bytes);
            }
        }
        if !raw.is_empty() {
            out.push_str(&String::from_utf8_lossy(&raw));
        }
        out
    }

    #[allow(dead_code)]
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special_tokens.get(name).copied()
    }
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if matches!(c1, b's' | b'd' | b'm' | b't') {
        return Some(2);
    }
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if (c1 == b'l' && c2 == b'l') || (c1 == b'v' && c2 == b'e') || (c1 == b'r' && c2 == b'e') {
            return Some(3);
        }
    }
    None
}

fn match_split_piece(s: &str) -> usize {
    // Branch 1: '(?i:[sdmt]|ll|ve|re)
    if let Some(n) = match_contraction(s) {
        return n;
    }

    let mut chars = s.char_indices().peekable();
    let (i0, c0) = match chars.next() {
        Some(v) => v,
        None => return 0,
    };
    debug_assert_eq!(i0, 0);

    // Branch 2: [^\r\n\p{L}\p{N}]?+\p{L}+
    if is_letter(c0) {
        let mut end = c0.len_utf8();
        while let Some(&(_, c)) = chars.peek() {
            if is_letter(c) {
                end += c.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        return end;
    }
    if c0 != '\r' && c0 != '\n' && !is_number(c0) {
        if let Some(&(_, c1)) = chars.peek() {
            if is_letter(c1) {
                let mut end = c0.len_utf8();
                while let Some(&(_, c)) = chars.peek() {
                    if is_letter(c) {
                        end += c.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                return end;
            }
        }
    }

    // Branch 3: \p{N} (single digit)
    if is_number(c0) {
        return c0.len_utf8();
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]++[\r\n]*`
    let mut is_punct_branch = false;
    let mut end = 0;
    if c0 == ' ' {
        if let Some(&(_, c1)) = chars.peek() {
            if !c1.is_whitespace() && !is_letter(c1) && !is_number(c1) {
                is_punct_branch = true;
                end = 1;
            }
        }
    } else if !c0.is_whitespace() && !is_letter(c0) && !is_number(c0) {
        is_punct_branch = true;
        end = c0.len_utf8();
    }
    if is_punct_branch {
        while let Some(&(_, c)) = chars.peek() {
            if !c.is_whitespace() && !is_letter(c) && !is_number(c) {
                end += c.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        while let Some(&(_, c)) = chars.peek() {
            if c == '\r' || c == '\n' {
                end += c.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        return end;
    }

    // Branch 5, 6, 7: whitespace (`\s*[\r\n]`, `\s+(?!\S)`, `\s+`)
    if c0.is_whitespace() {
        // Scan maximal whitespace run
        let mut ws_end = c0.len_utf8();
        let mut last_nl_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
            Some(ws_end)
        } else {
            None
        };
        let mut second_last_ws_end = 0usize;
        let mut ws_count = 1usize;
        while let Some(&(_, c)) = chars.peek() {
            if c.is_whitespace() {
                second_last_ws_end = ws_end;
                ws_end += c.len_utf8();
                ws_count += 1;
                if c == '\r' || c == '\n' {
                    last_nl_end = Some(ws_end);
                }
                chars.next();
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl_end {
            return nl_end;
        }
        // If followed by non-whitespace and >1 whitespace chars, match `\s+(?!\S)` (all but last space)
        if chars.peek().is_some() && ws_count > 1 {
            return second_last_ws_end;
        }
        return ws_end;
    }

    c0.len_utf8()
}
