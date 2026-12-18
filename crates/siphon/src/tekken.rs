//! Tekken v15 byte-BPE tokenizer loader, encoder, decoder, and Mistral v15 chat template
//! (used by Mistral 5 / `NemoChonk`).

use std::{collections::HashMap, fs, path::Path};

use anyhow::{Context as _, Result, bail, ensure};
use serde::Deserialize;

/// Special token IDs in Tekken v15 (`tekken.json`).
pub const BOS_ID: u32 = 1;
/// End-of-sequence token ID (`</s>`).
pub const EOS_ID: u32 = 2;
/// Start of user instruction (`[INST]`).
pub const INST_START_ID: u32 = 3;
/// End of user instruction (`[/INST]`).
pub const INST_END_ID: u32 = 4;
/// Start of available tools JSON array (`[AVAILABLE_TOOLS]`).
pub const AVAILABLE_TOOLS_START_ID: u32 = 5;
/// End of available tools JSON array (`[/AVAILABLE_TOOLS]`).
pub const AVAILABLE_TOOLS_END_ID: u32 = 6;
/// Start of tool results block (`[TOOL_RESULTS]`).
pub const TOOL_RESULTS_START_ID: u32 = 7;
/// End of tool results block (`[/TOOL_RESULTS]`).
pub const TOOL_RESULTS_END_ID: u32 = 8;
/// Start of an assistant tool call (`[TOOL_CALLS]`).
pub const TOOL_CALLS_ID: u32 = 9;
/// Start of system prompt (`[SYSTEM_PROMPT]`).
pub const SYSTEM_START_ID: u32 = 17;
/// End of system prompt (`[/SYSTEM_PROMPT]`).
pub const SYSTEM_END_ID: u32 = 18;
/// Start of tool result content (`[TOOL_CONTENT]`).
pub const TOOL_CONTENT_ID: u32 = 19;
/// Start of tool call arguments JSON (`[ARGS]`).
pub const ARGS_ID: u32 = 32;
/// Start of tool call ID (`[CALL_ID]`).
pub const CALL_ID_ID: u32 = 33;
/// Start of reasoning block (`[THINK]`).
pub const THINK_START_ID: u32 = 34;
/// End of reasoning block (`[/THINK]`).
pub const THINK_END_ID: u32 = 35;
/// Start of model settings block (`[MODEL_SETTINGS]`).
pub const MODEL_SETTINGS_START_ID: u32 = 36;
/// End of model settings block (`[/MODEL_SETTINGS]`).
pub const MODEL_SETTINGS_END_ID: u32 = 37;

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    default_num_special_tokens: usize,
    #[serde(default)]
    default_vocab_size: usize,
    #[serde(default)]
    version: String,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

/// Tekken v15 byte-BPE tokenizer loaded from `tekken.json`.
#[derive(Debug, Clone)]
pub struct TekkenTokenizer {
    num_special_tokens: u32,
    vocab_size: usize,
    version: String,
    /// BPE rank (`0..vocab.len()`) -> raw token bytes. Token ID = `rank + num_special_tokens`.
    rank_to_bytes: Vec<Vec<u8>>,
    /// Raw token bytes -> BPE rank (`0..vocab.len()`).
    bytes_to_rank: HashMap<Vec<u8>, u32>,
    /// Special token ID (`0..num_special_tokens`) -> `(token_str, is_control)`.
    special_by_id: HashMap<u32, (String, bool)>,
    /// Special token string -> token ID.
    special_by_str: HashMap<String, u32>,
}

impl TekkenTokenizer {
    /// Loads `tekken.json` from a checkpoint directory or direct file path.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, parsed, or contains invalid base64 entries.
    pub fn load(path_or_dir: impl AsRef<Path>) -> Result<Self> {
        let p = path_or_dir.as_ref();
        let file_path = if p.is_dir() {
            p.join("tekken.json")
        } else {
            p.to_path_buf()
        };
        let raw = fs::read_to_string(&file_path)
            .with_context(|| format!("reading Tekken tokenizer {}", file_path.display()))?;
        Self::from_json_str(&raw)
    }

    /// Parses a Tekken tokenizer from a JSON string.
    ///
    /// # Errors
    ///
    /// Returns an error on malformed JSON or base64 vocab entries.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let parsed: TekkenFile = serde_json::from_str(json).context("parsing tekken.json")?;
        let num_special_tokens = u32::try_from(parsed.config.default_num_special_tokens)
            .context("default_num_special_tokens exceeds u32")?;

        let max_rank = parsed
            .vocab
            .iter()
            .map(|v| v.rank as usize)
            .max()
            .map_or(0, |m| m + 1);
        let mut rank_to_bytes = vec![Vec::new(); max_rank];
        let mut bytes_to_rank = HashMap::with_capacity(parsed.vocab.len());
        for entry in parsed.vocab {
            let bytes = decode_base64(&entry.token_bytes)
                .with_context(|| format!("decoding base64 for Tekken rank {}", entry.rank))?;
            let r = entry.rank as usize;
            bytes_to_rank.entry(bytes.clone()).or_insert(entry.rank);
            rank_to_bytes[r] = bytes;
        }

        let mut special_by_id = HashMap::with_capacity(parsed.special_tokens.len());
        let mut special_by_str = HashMap::with_capacity(parsed.special_tokens.len());
        for sp in parsed.special_tokens {
            special_by_id.insert(sp.rank, (sp.token_str.clone(), sp.is_control));
            special_by_str.insert(sp.token_str, sp.rank);
        }

        let vocab_size = if parsed.config.default_vocab_size > 0 {
            parsed.config.default_vocab_size
        } else {
            num_special_tokens as usize + rank_to_bytes.len()
        };

        Ok(Self {
            num_special_tokens,
            vocab_size,
            version: parsed.config.version,
            rank_to_bytes,
            bytes_to_rank,
            special_by_id,
            special_by_str,
        })
    }

    /// Total vocabulary size (special tokens + BPE tokens).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Tokenizer version string (e.g. `"v15"`).
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Looks up a special token ID by exact text (e.g. `"[INST]"` -> `Some(3)`).
    #[must_use]
    pub fn special_id(&self, token_str: &str) -> Option<u32> {
        self.special_by_str.get(token_str).copied()
    }

    /// Returns whether `id` is a special/control token (`id < num_special_tokens`).
    #[must_use]
    pub const fn is_special(&self, id: u32) -> bool {
        id < self.num_special_tokens
    }

    /// Total count of reserved special token IDs (`0..num_special_tokens`).
    #[must_use]
    pub const fn num_special_tokens(&self) -> u32 {
        self.num_special_tokens
    }

    /// Encodes plain UTF-8 text into Tekken BPE token IDs (without adding BOS/EOS).
    #[must_use]
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in split_tekken_pieces(text) {
            self.encode_piece_into(piece.as_bytes(), &mut out);
        }
        out
    }

    /// Encodes a Mistral v15 chat prompt with optional `reasoning_effort` (`"low"`, `"high"`,
    /// `"max"`) and optional system prompt:
    ///
    /// `<s>` `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`
    /// `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` `[INST]...[/INST]`
    #[must_use]
    pub fn encode_chat(
        &self,
        system: Option<&str>,
        user: &str,
        reasoning_effort: Option<&str>,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        ids.push(self.special_id("<s>").unwrap_or(BOS_ID));

        if let Some(effort) = reasoning_effort {
            let start = self
                .special_id("[MODEL_SETTINGS]")
                .unwrap_or(MODEL_SETTINGS_START_ID);
            let end = self
                .special_id("[/MODEL_SETTINGS]")
                .unwrap_or(MODEL_SETTINGS_END_ID);
            ids.push(start);
            let json = format!(r#"{{"reasoning_effort": "{effort}"}}"#);
            ids.extend(self.encode_text(&json));
            ids.push(end);
        }

        if let Some(sys) = system
            && !sys.is_empty()
        {
            let start = self
                .special_id("[SYSTEM_PROMPT]")
                .unwrap_or(SYSTEM_START_ID);
            let end = self.special_id("[/SYSTEM_PROMPT]").unwrap_or(SYSTEM_END_ID);
            ids.push(start);
            ids.extend(self.encode_text(sys));
            ids.push(end);
        }

        ids.push(self.special_id("[INST]").unwrap_or(INST_START_ID));
        ids.extend(self.encode_text(user));
        ids.push(self.special_id("[/INST]").unwrap_or(INST_END_ID));
        ids
    }

    /// Decodes a sequence of Tekken token IDs into a UTF-8 string.
    ///
    /// When `skip_special` is `false`, special tokens (like `[THINK]` / `[/THINK]`) are
    /// rendered verbatim. When `skip_special` is `true`, control tokens are omitted while
    /// non-control special tokens (`[THINK]` / `[/THINK]`) are still emitted unless
    /// `skip_all_special` is desired.
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_control: bool) -> String {
        let mut result = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            if id < self.num_special_tokens {
                if let Some((tok_str, is_control)) = self.special_by_id.get(&id)
                    && (!skip_control || !is_control)
                {
                    flush_bytes(&mut byte_buf, &mut result);
                    result.push_str(tok_str);
                }
            } else {
                let rank = (id - self.num_special_tokens) as usize;
                if let Some(bytes) = self.rank_to_bytes.get(rank) {
                    byte_buf.extend_from_slice(bytes);
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut result);
        result
    }

    /// Returns the raw byte representation of a single non-special token, or its special string.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if id < self.num_special_tokens {
            self.special_by_id.get(&id).map(|(s, _)| s.as_bytes())
        } else {
            let rank = (id - self.num_special_tokens) as usize;
            self.rank_to_bytes.get(rank).map(Vec::as_slice)
        }
    }

    fn encode_piece_into(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.bytes_to_rank.get(piece) {
            out.push(rank + self.num_special_tokens);
            return;
        }
        if piece.len() == 1 {
            // Single byte fallback: Tekken's first 256 BPE ranks are the 256 byte values.
            out.push(u32::from(piece[0]) + self.num_special_tokens);
            return;
        }

        // Standard Tiktoken/Byte-BPE rank-merge algorithm: maintain part boundaries
        // `(start_byte_offset, rank_of_merged_pair_with_next)`.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 1 < piece.len() {
                self.bytes_to_rank
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts.iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge `parts[min_idx]` and `parts[min_idx + 1]` by removing `min_idx + 1`.
            parts.remove(min_idx + 1);

            // Recompute merge rank for `min_idx` with its new neighbor `min_idx + 1`.
            let new_rank = if min_idx + 2 < parts.len() {
                let s = parts[min_idx].0;
                let e = parts[min_idx + 2].0;
                self.bytes_to_rank
                    .get(&piece[s..e])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts[min_idx].1 = new_rank;

            // Recompute merge rank for `min_idx - 1` with the newly expanded `min_idx`.
            if min_idx > 0 {
                let s = parts[min_idx - 1].0;
                let e = parts[min_idx + 1].0;
                parts[min_idx - 1].1 = self
                    .bytes_to_rank
                    .get(&piece[s..e])
                    .copied()
                    .unwrap_or(u32::MAX);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.bytes_to_rank.get(slice) {
                out.push(rank + self.num_special_tokens);
            } else {
                for &b in slice {
                    out.push(u32::from(b) + self.num_special_tokens);
                }
            }
        }
    }
}

/// Splits UTF-8 text into Tekken v15 pre-tokenization pieces matching the Tekken regex:
/// - Optional non-letter/non-number prefix (not `\r`/`\n`) + Unicode letters
/// - Digits grouped in right-to-left chunks of up to 3 (matching `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`)
/// - Optional leading space + punctuation + trailing `[\r\n/]*`
/// - Whitespace + newlines, trailing whitespace before non-whitespace, or remaining whitespace.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass Unicode scanner covering all Tekken v15 regex branches"
)]
fn split_tekken_pieces(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let rest = &text[i..];
        let mut chars = rest.char_indices();
        let Some((_, c0)) = chars.next() else {
            break;
        };

        // Branch 1 & 2: optional non-letter/non-digit/non-newline prefix + letters
        if is_letter(c0) {
            let end = scan_letters(rest, 0);
            pieces.push(&rest[..end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
            let c0_len = c0.len_utf8();
            if let Some(c1) = rest[c0_len..].chars().next()
                && is_letter(c1)
            {
                let end = scan_letters(rest, c0_len);
                pieces.push(&rest[..end]);
                i += end;
                continue;
            }
        }

        // Branch 3: digits grouped right-to-left in 3s (e.g. 12345 -> "12", "345").
        if c0.is_numeric() {
            let mut run_end = 0;
            let mut digit_offsets = Vec::new();
            for (off, ch) in rest.char_indices() {
                if ch.is_numeric() {
                    digit_offsets.push(off);
                    run_end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            let n = digit_offsets.len();
            let first_len = match n % 3 {
                0 => 3,
                r => r,
            };
            let mut pos = 0;
            let mut chunk = first_len;
            while pos < n {
                let start_b = digit_offsets[pos];
                let end_b = if pos + chunk < n {
                    digit_offsets[pos + chunk]
                } else {
                    run_end
                };
                pieces.push(&rest[start_b..end_b]);
                pos += chunk;
                chunk = 3;
            }
            i += run_end;
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        if c0 == ' ' {
            if let Some(c1) = rest[1..].chars().next()
                && !c1.is_whitespace()
                && !is_letter(c1)
                && !c1.is_numeric()
            {
                let end = scan_punct_and_trail(rest, 1);
                pieces.push(&rest[..end]);
                i += end;
                continue;
            }
        } else if !c0.is_whitespace() && !is_letter(c0) && !c0.is_numeric() {
            let end = scan_punct_and_trail(rest, 0);
            pieces.push(&rest[..end]);
            i += end;
            continue;
        }

        // Branch 5, 6, 7: whitespace (`\s*[\r\n]+` | `\s+(?!\S)` | `\s+`)
        let mut ws_end = 0;
        let mut last_nl_end = None;
        for (off, ch) in rest.char_indices() {
            if ch.is_whitespace() {
                ws_end = off + ch.len_utf8();
                if ch == '\r' || ch == '\n' {
                    last_nl_end = Some(ws_end);
                }
            } else {
                break;
            }
        }
        if let Some(nl_end) = last_nl_end {
            pieces.push(&rest[..nl_end]);
            i += nl_end;
            continue;
        }
        // `\s+(?!\S)`: if followed by non-whitespace and there are multiple whitespace chars,
        // keep the last whitespace char attached to the next token.
        if ws_end < rest.len() {
            let ws_str = &rest[..ws_end];
            if let Some((last_ws_off, _)) = ws_str.char_indices().next_back()
                && last_ws_off > 0
            {
                pieces.push(&rest[..last_ws_off]);
                i += last_ws_off;
                continue;
            }
        }
        pieces.push(&rest[..ws_end]);
        i += ws_end;
    }

    pieces
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn scan_letters(s: &str, start: usize) -> usize {
    let mut end = start;
    let mut seen_lower = false;
    for (rel, ch) in s[start..].char_indices() {
        if !is_letter(ch) {
            break;
        }
        if ch.is_uppercase() {
            if seen_lower {
                break;
            }
        } else {
            seen_lower = true;
        }
        end = start + rel + ch.len_utf8();
    }
    end
}

fn scan_punct_and_trail(s: &str, start: usize) -> usize {
    let mut end = start;
    let mut in_trail = false;
    for (rel, ch) in s[start..].char_indices() {
        if !in_trail {
            if !ch.is_whitespace() && !is_letter(ch) && !ch.is_numeric() {
                end = start + rel + ch.len_utf8();
                continue;
            }
            in_trail = true;
        }
        if ch == '\r' || ch == '\n' || ch == '/' {
            end = start + rel + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

/// Decodes standard RFC-4648 base64 without external crate dependencies.
fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a' + 26),
            b'0'..=b'9' => u32::from(b - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => bail!("invalid base64 byte 0x{b:02x}"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    ensure!(bits < 8, "corrupted base64 state");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_standard_vectors() {
        assert_eq!(decode_base64("AA==").expect("b64"), vec![0]);
        assert_eq!(decode_base64("AQ==").expect("b64"), vec![1]);
        assert_eq!(decode_base64("aGVsbG8=").expect("b64"), b"hello");
        assert_eq!(
            decode_base64("SGVsbG8gd29ybGQh").expect("b64"),
            b"Hello world!"
        );
    }

    #[test]
    fn tekken_digit_and_word_splitting() {
        assert_eq!(split_tekken_pieces("12345"), vec!["12", "345"]);
        assert_eq!(split_tekken_pieces("123456"), vec!["123", "456"]);
        assert_eq!(
            split_tekken_pieces("Hello, world!"),
            vec!["Hello", ",", " world", "!"]
        );
    }

    #[test]
    fn tekken_roundtrip_on_synthetic_vocab() {
        let json = r#"{
            "config": {"default_num_special_tokens": 10, "default_vocab_size": 270, "version": "v15"},
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false}
            ],
            "vocab": [
                {"rank": 0, "token_bytes": "aA=="},
                {"rank": 1, "token_bytes": "aQ=="},
                {"rank": 2, "token_bytes": "aGk="}
            ]
        }"#;
        let tok = TekkenTokenizer::from_json_str(json).expect("parse synthetic tekken");
        let ids = tok.encode_text("hi");
        assert_eq!(ids, vec![12]);
        assert_eq!(tok.decode(&ids, true), "hi");
    }

    #[test]
    fn tekken_loads_local_nemochonk_if_present() {
        let path = Path::new("/Users/hxyulin/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json");
        if !path.is_file() {
            return;
        }
        let tok = TekkenTokenizer::load(path).expect("load NemoChonk tekken.json");
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.version(), "v15");
        let text = "How many primes are there below 100? Answer: 25 (e.g. 2, 3, 5, 97).";
        let ids = tok.encode_text(text);
        assert_ne!(ids, Vec::<u32>::new());
        assert_eq!(tok.decode(&ids, true), text);

        let chat = tok.encode_chat(Some("Be concise."), "What is 2+2?", Some("high"));
        assert_eq!(chat[0], BOS_ID);
        assert_eq!(chat[1], MODEL_SETTINGS_START_ID);
        assert!(chat.contains(&INST_START_ID));
        assert_eq!(*chat.last().expect("non-empty"), INST_END_ID);
    }
}
