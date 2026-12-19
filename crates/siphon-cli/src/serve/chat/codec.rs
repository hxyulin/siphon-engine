//! Byte-level BPE decode lookup table and bounded LRU prompt-chunk encode cache.

use std::{
    collections::VecDeque,
    hash::{DefaultHasher, Hash as _, Hasher as _},
};

use tokenizers::{DecoderWrapper, Tokenizer};

pub(super) struct ByteTable {
    bytes: Vec<u8>,
    offsets: Vec<u32>,
}

impl ByteTable {
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Option<Self> {
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let inv = byte_level_inverse();
        let vocab_len = tokenizer.get_vocab_size(true);
        let max_added = tokenizer
            .get_added_tokens_decoder()
            .keys()
            .copied()
            .max()
            .map_or(0, |id| id as usize + 1);
        let len = vocab_len.max(max_added);
        let mut bytes = Vec::with_capacity(len * 6);
        let mut offsets = Vec::with_capacity(len + 1);
        let mut scratch = Vec::with_capacity(64);
        for id in 0..len {
            offsets.push(u32::try_from(bytes.len()).ok()?);
            let Ok(id_u32) = u32::try_from(id) else {
                break;
            };
            if let Some(tok) = tokenizer.id_to_token(id_u32) {
                scratch.clear();
                let mut all_mapped = true;
                for c in tok.chars() {
                    let code = c as usize;
                    if code < inv.len() && inv[code] != u16::MAX {
                        scratch.push(inv[code] as u8);
                    } else {
                        all_mapped = false;
                        break;
                    }
                }
                if all_mapped {
                    bytes.extend_from_slice(&scratch);
                } else {
                    bytes.extend_from_slice(tok.as_bytes());
                }
            }
        }
        offsets.push(u32::try_from(bytes.len()).ok()?);
        Some(Self { bytes, offsets })
    }

    #[inline]
    pub(super) fn get(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        let Some(&end) = self.offsets.get(idx + 1) else {
            return &[];
        };
        let start = self.offsets[idx] as usize;
        &self.bytes[start..end as usize]
    }
}

/// Inverse of GPT-2's `bytes_to_unicode` map, matching `tokenizers`'s `ByteLevel` decoder.
pub(super) fn byte_level_inverse() -> [u16; 512] {
    let mut map = [u16::MAX; 512];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        map[usize::from(b)] = u16::from(b);
    }
    let mut n = 0usize;
    for b in 0..=255u8 {
        if map[usize::from(b)] == u16::MAX {
            map[256 + n] = u16::from(b);
            n += 1;
        }
    }
    map
}

/// Minimum UTF-8 byte length eligible for the per-segment tokenizer cache.
/// Shorter strings (roles, headers, short turns) tokenize in microseconds without locking.
pub(super) const ENCODE_CACHE_MIN_BYTES: usize = 256;
/// Maximum cached segments in [`EncodeCache`].
const ENCODE_CACHE_MAX_ENTRIES: usize = 32;
/// Maximum combined RAM (UTF-8 key + token ids) held by [`EncodeCache`] (16 MiB).
const ENCODE_CACHE_MAX_BYTES: usize = 16 << 20;

struct EncodeCacheEntry {
    hash: u64,
    text: String,
    ids: Vec<u32>,
}

impl EncodeCacheEntry {
    fn byte_len(&self) -> usize {
        self.text.len() + std::mem::size_of_val(self.ids.as_slice())
    }
}

/// Bounded exact-match LRU cache for large repeated text segments (system prompts, tool
/// schemas, multi-turn histories, and long-context warm next-turn prompts).
#[derive(Default)]
pub(super) struct EncodeCache {
    entries: VecDeque<EncodeCacheEntry>,
    pub(super) bytes: usize,
}

impl EncodeCache {
    pub(super) fn hash_text(text: &str) -> u64 {
        let mut h = DefaultHasher::new();
        text.hash(&mut h);
        h.finish()
    }

    pub(super) fn get_into(&mut self, hash: u64, text: &str, out: &mut Vec<u32>) -> bool {
        let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.text.len() == text.len() && e.text == text)
        else {
            return false;
        };
        if let Some(entry) = self.entries.remove(idx) {
            out.extend_from_slice(&entry.ids);
            self.entries.push_front(entry);
            return true;
        }
        false
    }

    pub(super) fn insert(&mut self, hash: u64, text: &str, ids: &[u32]) {
        let entry_bytes = text.len() + std::mem::size_of_val(ids);
        if entry_bytes > ENCODE_CACHE_MAX_BYTES {
            return;
        }
        if let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.text.len() == text.len() && e.text == text)
            && let Some(old) = self.entries.remove(idx)
        {
            self.bytes = self.bytes.saturating_sub(old.byte_len());
        }
        while (self.entries.len() >= ENCODE_CACHE_MAX_ENTRIES
            || self.bytes.saturating_add(entry_bytes) > ENCODE_CACHE_MAX_BYTES)
            && let Some(evicted) = self.entries.pop_back()
        {
            self.bytes = self.bytes.saturating_sub(evicted.byte_len());
        }
        let entry = EncodeCacheEntry {
            hash,
            text: text.to_owned(),
            ids: ids.to_vec(),
        };
        self.bytes = self.bytes.saturating_add(entry.byte_len());
        self.entries.push_front(entry);
    }
}
