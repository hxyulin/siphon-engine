//! NVMe disk-offloaded Engram subsystem for DeepSeek-V4.1-Flash.
//!
//! Implements the exact Engram hash layout, NumPy `SeedSequence` + `PCG64` hash multipliers,
//! Unicode-normalized compressed token vocabulary map, rolling XOR n-gram state with O(1)
//! speculative verify rollback, and a zero-copy `pread` + striped RAM LRU cache + background
//! prefetch engine reading directly from raw `.safetensors` shards on disk.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::File,
    io::Read as _,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

#[cfg(unix)]
use std::os::unix::fs::FileExt as _;

use anyhow::{Context as _, Result, bail, ensure};
use half::bf16;
use serde_json::Value;
use unicode_categories::UnicodeCategories as _;
use unicode_normalization_alignments::UnicodeNormalization as _;

use crate::nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32, ue8m0_to_f32};

/// Default striped RAM LRU cache budget for Engram rows (`4 GiB`, ~31.5M MXFP4 rows at 136 B/row).
pub const DEFAULT_ENGRAM_CACHE_BYTES: usize = 4 * 1024 * 1024 * 1024;
/// Environment variable overriding the default Engram RAM LRU cache budget in MiB
/// (e.g., `SIPHON_ENGRAM_CACHE_MIB=10240` for `10 GiB`; `0` disables RAM caching).
pub const ENGRAM_CACHE_MIB_ENV: &str = "SIPHON_ENGRAM_CACHE_MIB";
/// Number of independent LRU cache stripes (power of 2) to minimize lock contention across
/// concurrent prefetch workers and foreground decode lookups.
const CACHE_STRIPES: usize = 64;
/// Number of concurrent `pread` worker threads (matches Gen4 NVMe queue depth).
const PREFETCH_WORKERS: usize = 8;
/// Row-count threshold (`>= 2`) at which fetches deduplicate, sort by ascending file offset
/// for NVMe elevator coalescing, and parallelize disk misses across [`PREFETCH_WORKERS`] threads.
const PREFILL_DEDUP_THRESHOLD: usize = 2;

/// Parses an optional `SIPHON_ENGRAM_CACHE_MIB` string into a byte budget, falling back to
/// [`DEFAULT_ENGRAM_CACHE_BYTES`] (`4 GiB`) when unset or blank.
pub fn parse_engram_cache_mib(raw: Option<&str>) -> Result<usize> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_ENGRAM_CACHE_BYTES);
    };
    let mib: u64 = val.parse().with_context(|| {
        format!("invalid {ENGRAM_CACHE_MIB_ENV}={val:?}: expected non-negative integer MiB")
    })?;
    let bytes_u64 = mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| anyhow::anyhow!("{ENGRAM_CACHE_MIB_ENV}={mib} overflows u64 bytes"))?;
    usize::try_from(bytes_u64)
        .with_context(|| format!("{ENGRAM_CACHE_MIB_ENV}={mib} MiB overflows usize"))
}

/// Resolves the Engram RAM LRU cache budget in bytes from [`ENGRAM_CACHE_MIB_ENV`]
/// (`SIPHON_ENGRAM_CACHE_MIB`) or falls back to [`DEFAULT_ENGRAM_CACHE_BYTES`] (`4 GiB`).
pub fn resolve_engram_cache_bytes() -> Result<usize> {
    let raw = std::env::var(ENGRAM_CACHE_MIB_ENV).ok();
    parse_engram_cache_mib(raw.as_deref())
}
/// Magic header for binary cached `engram_token_map.bin` files.
const TOKEN_MAP_MAGIC: &[u8; 4] = b"ENGR";
/// Sentinel marking a dead token (e.g. an image span) that blocks n-gram lookback.
pub const ENGRAM_DEAD_TOKEN: i32 = -1;

// ---------------------------------------------------------------------------
// 1. Deterministic u64 Miller-Rabin primality & exact prime bucket layout
// ---------------------------------------------------------------------------

#[inline]
fn mod_pow_u64(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let m = u128::from(modulus);
    let mut result = 1u128;
    let mut b = u128::from(base) % m;
    while exp > 0 {
        if (exp & 1) != 0 {
            result = (result * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    let _ = &mut base;
    result as u64
}

/// Deterministic Miller-Rabin primality test exact for all `u64` (`< 2^64`).
#[must_use]
pub fn is_prime_u64(candidate: u64) -> bool {
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if candidate < 2 {
        return false;
    }
    for prime in SMALL_PRIMES {
        if candidate == prime {
            return true;
        }
        if candidate.is_multiple_of(prime) {
            return false;
        }
    }
    let d_full = candidate - 1;
    let tz = d_full.trailing_zeros();
    let odd_part = d_full >> tz;
    let modulus = u128::from(candidate);

    'witness: for base in SMALL_PRIMES {
        let mut x = mod_pow_u64(base, odd_part, candidate);
        if x == 1 || x == candidate - 1 {
            continue;
        }
        for _ in 1..tz {
            x = ((u128::from(x) * u128::from(x)) % modulus) as u64;
            if x == candidate - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// Returns the smallest prime strictly greater than `start` that is not in `seen_primes`.
#[must_use]
pub fn find_next_prime<S: std::hash::BuildHasher>(
    start: u64,
    seen_primes: &HashSet<u64, S>,
) -> u64 {
    let mut candidate = start.saturating_add(1);
    while !is_prime_u64(candidate) || seen_primes.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

/// Bucket layout of the per-layer Engram n-gram hash tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramLayout {
    /// Maximum n-gram length (`4` -> 2-gram, 3-gram, 4-gram).
    pub max_ngram_size: usize,
    /// Zero-indexed decoder layer IDs that host an Engram module (e.g. `[1, 14]`).
    pub layer_ids: Vec<usize>,
    /// Total rows per Engram layer table (`[384_006_168, 384_016_682]`).
    pub num_embeddings: Vec<u64>,
    /// `[layer][ngram_idx (0..max_ngram_size-1)][head]` prime bucket moduli.
    pub primes: Vec<Vec<Vec<u64>>>,
    /// `[layer][n_hash_cols]` cumulative row offset for each `(ngram, head)` bucket.
    pub offsets: Vec<Vec<u64>>,
    /// Number of hash heads per n-gram order (`8`).
    pub n_heads: usize,
    /// Embedding dimension per retrieved hash row (`256`).
    pub head_dim: usize,
}

impl EngramLayout {
    /// Constructs an [`EngramLayout`] matching `engram.py`'s `EngramLayout.from_args`.
    ///
    /// If `expected_num_embeddings` is non-empty, validates that each layer's sum of prime
    /// buckets matches the configured table size exactly.
    pub fn build(
        layer_ids: Vec<usize>,
        max_ngram_size: usize,
        engram_vocab_size: u64,
        n_heads: usize,
        head_dim: usize,
        expected_num_embeddings: &[u64],
    ) -> Result<Self> {
        ensure!(
            max_ngram_size >= 2,
            "engram_max_ngram_size ({max_ngram_size}) must be >= 2"
        );
        ensure!(n_heads > 0, "engram_n_heads must be positive");
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(32),
            "engram_head_dim ({head_dim}) must be a positive multiple of 32"
        );
        ensure!(
            engram_vocab_size > 1,
            "engram_vocab_size ({engram_vocab_size}) must be > 1"
        );
        if !expected_num_embeddings.is_empty() {
            ensure!(
                expected_num_embeddings.len() == layer_ids.len(),
                "engram_num_embeddings len ({}) != engram_layer_ids len ({})",
                expected_num_embeddings.len(),
                layer_ids.len()
            );
        }

        let mut seen = HashSet::with_capacity(layer_ids.len() * (max_ngram_size - 1) * n_heads);
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut offsets = Vec::with_capacity(layer_ids.len());
        let mut num_embeddings = Vec::with_capacity(layer_ids.len());

        for (layer_idx, &layer_id) in layer_ids.iter().enumerate() {
            let mut per_ngram = Vec::with_capacity(max_ngram_size - 1);
            let mut layer_offsets = Vec::with_capacity((max_ngram_size - 1) * n_heads);
            let mut running = 0u64;
            for _ in 0..(max_ngram_size - 1) {
                let mut sizes = Vec::with_capacity(n_heads);
                let mut current = engram_vocab_size - 1;
                for _ in 0..n_heads {
                    current = find_next_prime(current, &seen);
                    seen.insert(current);
                    layer_offsets.push(running);
                    running = running
                        .checked_add(current)
                        .ok_or_else(|| anyhow::anyhow!("engram bucket sum overflow"))?;
                    sizes.push(current);
                }
                per_ngram.push(sizes);
            }
            if let Some(&expected) = expected_num_embeddings.get(layer_idx) {
                ensure!(
                    running == expected,
                    "engram layer {layer_id} prime bucket sum ({running}) != configured engram_num_embeddings ({expected})"
                );
            }
            primes.push(per_ngram);
            offsets.push(layer_offsets);
            num_embeddings.push(running);
        }

        Ok(Self {
            max_ngram_size,
            layer_ids,
            num_embeddings,
            primes,
            offsets,
            n_heads,
            head_dim,
        })
    }

    /// Builds an [`EngramLayout`] directly from an architecture-level [`siphon::EngramSpec`].
    pub fn from_spec(spec: &siphon::EngramSpec) -> Result<Self> {
        Self::build(
            spec.layer_ids.clone(),
            spec.max_ngram_size,
            spec.vocab_size,
            spec.n_heads,
            spec.head_dim,
            &spec.num_embeddings,
        )
    }

    /// Number of hash columns fetched per token per Engram layer (`(max_ngram_size - 1) * n_heads`).
    #[must_use]
    pub const fn n_hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    /// Returns the index into `layer_ids` for decoder `layer_id`, if it has an Engram module.
    #[must_use]
    pub fn layer_index(&self, layer_id: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer_id)
    }
}

// ---------------------------------------------------------------------------
// 2. Bit-exact NumPy 1.26+/2.x SeedSequence + PCG64 + Lemire bounded integers
// ---------------------------------------------------------------------------

const SEED_SEQ_INIT_A: u32 = 0x43b0_d7e5;
const SEED_SEQ_MULT_A: u32 = 0x931e_8875;
const SEED_SEQ_INIT_B: u32 = 0x8b51_f9dd;
const SEED_SEQ_MULT_B: u32 = 0x58f3_8ded;
const SEED_SEQ_MIX_MULT_L: u32 = 0xca01_f9dd;
const SEED_SEQ_MIX_MULT_R: u32 = 0x4973_f715;
const SEED_SEQ_XSHIFT: u32 = 16;

/// Pure-Rust implementation of NumPy's `numpy.random.SeedSequence` (pool size 4).
#[derive(Debug, Clone)]
pub struct NumPySeedSequence {
    mixer: [u32; 4],
}

impl NumPySeedSequence {
    /// Initializes a `SeedSequence` from a single non-negative integer seed, matching
    /// `np.random.SeedSequence(seed)`.
    #[must_use]
    pub fn from_u64(seed: u64) -> Self {
        let mut entropy = Vec::with_capacity(2);
        let lo = (seed & 0xFFFF_FFFF) as u32;
        let hi = (seed >> 32) as u32;
        entropy.push(lo);
        if hi != 0 {
            entropy.push(hi);
        }
        Self::from_u32_entropy(&entropy)
    }

    /// Initializes a `SeedSequence` from a slice of little-endian 32-bit entropy words.
    #[must_use]
    pub fn from_u32_entropy(entropy: &[u32]) -> Self {
        let mut hash_const = SEED_SEQ_INIT_A;
        let mut hashmix = |mut value: u32| -> u32 {
            value ^= hash_const;
            hash_const = hash_const.wrapping_mul(SEED_SEQ_MULT_A);
            value = value.wrapping_mul(hash_const);
            value ^= value >> SEED_SEQ_XSHIFT;
            value
        };
        let mix = |x: u32, y: u32| -> u32 {
            let mut result = SEED_SEQ_MIX_MULT_L
                .wrapping_mul(x)
                .wrapping_sub(SEED_SEQ_MIX_MULT_R.wrapping_mul(y));
            result ^= result >> SEED_SEQ_XSHIFT;
            result
        };

        let mut mixer = [0u32; 4];
        for (i, slot) in mixer.iter_mut().enumerate() {
            let e = entropy.get(i).copied().unwrap_or(0);
            *slot = hashmix(e);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    let h = hashmix(mixer[i_src]);
                    mixer[i_dst] = mix(mixer[i_dst], h);
                }
            }
        }
        for &e in entropy.iter().skip(4) {
            for slot in &mut mixer {
                let h = hashmix(e);
                *slot = mix(*slot, h);
            }
        }
        Self { mixer }
    }

    /// Generates `N` `u64` state words matching `SeedSequence.generate_state(N, dtype=np.uint64)`.
    #[must_use]
    pub fn generate_state_u64<const N: usize>(&self) -> [u64; N] {
        let mut hash_const = SEED_SEQ_INIT_B;
        let mut next_u32 = |i: usize| -> u32 {
            let mut data_val = self.mixer[i % 4];
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(SEED_SEQ_MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> SEED_SEQ_XSHIFT;
            data_val
        };
        let mut out = [0u64; N];
        for (k, slot) in out.iter_mut().enumerate() {
            let lo = next_u32(2 * k);
            let hi = next_u32(2 * k + 1);
            *slot = u64::from(lo) | (u64::from(hi) << 32);
        }
        out
    }
}

/// Bit-exact pure-Rust implementation of NumPy's `PCG64` (`pcg_setseq_128_xsl_rr_64_random_r`).
#[derive(Debug, Clone)]
pub struct NumPyPcg64 {
    state: u128,
    inc: u128,
}

impl NumPyPcg64 {
    const MULTIPLIER: u128 = (0x2360_ed05_1fc6_5da4_u128 << 64) | 0x4385_df64_9fcc_f645_u128;

    /// Creates a `PCG64` generator matching `np.random.default_rng(seed)`.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let state_words = NumPySeedSequence::from_u64(seed).generate_state_u64::<4>();
        let initstate = (u128::from(state_words[0]) << 64) | u128::from(state_words[1]);
        let initseq = (u128::from(state_words[2]) << 64) | u128::from(state_words[3]);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.inc);
    }

    /// Generates the next 64-bit unsigned integer (`pcg64_next64`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let xored = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        xored.rotate_right(rot)
    }

    /// Draws a uniform integer in `[0, bound)` using Lemire's method, matching
    /// `np.random.Generator.integers(0, bound, dtype=np.int64)`.
    #[inline]
    pub fn integers_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let b = u128::from(bound);
        let mut m = u128::from(self.next_u64()) * b;
        let mut lo = m as u64;
        if lo < bound {
            let thresh = bound.wrapping_neg() % bound;
            while lo < thresh {
                m = u128::from(self.next_u64()) * b;
                lo = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Computes the exact per-`(layer, lookback)` odd `i64` hash multipliers matching `engram.py`'s
/// `compute_hash_multipliers` bit-for-bit.
#[must_use]
pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    let vocab = i64::try_from(compressed_vocab_size.max(1)).expect("vocab fits i64");
    let multiplier_bound = ((i64::MAX / vocab) / 2).max(1).cast_unsigned();
    layer_ids
        .iter()
        .map(|&layer_id| {
            let mut rng = NumPyPcg64::from_seed(10_007u64 * (layer_id as u64));
            (0..max_ngram_size)
                .map(|_| {
                    let v = rng.integers_u64(multiplier_bound).cast_signed();
                    v * 2 + 1
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 3. Compressed Token Map (tokenizer.json normalizer + engram_token_map.bin)
// ---------------------------------------------------------------------------

/// Applies DeepSeek-V4.1's exact Engram token normalizer:
/// `NFKC -> NFD -> StripAccents -> Lowercase -> collapse [ \t\r\n]+ -> preserve single " " -> Strip`.
///
/// Matches Hugging Face `tokenizers::normalizers::StripAccents`, which strips all Unicode Mark
/// categories (`Mn` nonspacing + `Mc` spacing combining + `Me` enclosing via `is_mark()`).
#[must_use]
pub fn normalize_engram_str(text: &str) -> String {
    let nfkc: String = text.nfkc().map(|(c, _)| c).collect();
    let stripped: String = nfkc
        .nfd()
        .map(|(c, _)| c)
        .filter(|c| !c.is_mark())
        .flat_map(char::to_lowercase)
        .collect();

    // Collapse runs of `[ \t\r\n]+` into a single ASCII space `' '`.
    let mut collapsed = String::with_capacity(stripped.len());
    let mut in_ascii_ws = false;
    for c in stripped.chars() {
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !in_ascii_ws {
                collapsed.push(' ');
                in_ascii_ws = true;
            }
        } else {
            in_ascii_ws = false;
            collapsed.push(c);
        }
    }

    // Preserve a token that collapsed to exactly a single space; otherwise trim Unicode whitespace.
    if collapsed == " " {
        return collapsed;
    }
    collapsed.trim().to_owned()
}

/// Builds the inverse GPT-2 ByteLevel `char -> u8` map matching Hugging Face `decoders::ByteLevel`.
fn byte_level_char_to_byte() -> HashMap<char, u8> {
    let mut direct = [false; 256];
    let mut map = HashMap::with_capacity(256);
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        direct[usize::from(b)] = true;
        map.insert(char::from(b), b);
    }
    let mut extra = 0u32;
    for (b, &is_direct) in direct.iter().enumerate() {
        if !is_direct {
            let ch = char::from_u32(256 + extra).expect("valid BMP char");
            #[expect(clippy::cast_possible_truncation, reason = "b in 0..256")]
            map.insert(ch, b as u8);
            extra += 1;
        }
    }
    map
}

/// Decodes a single ByteLevel BPE token string into raw bytes -> UTF-8 (lossy on partial sequences).
fn decode_byte_level_token(raw: &str, c2b: &HashMap<char, u8>) -> String {
    let mut bytes = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        if let Some(&b) = c2b.get(&ch) {
            bytes.push(b);
        } else {
            let mut buf = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Builds `(lookup, compressed_vocab_size)` directly from a Hugging Face `tokenizer.json` string,
/// matching `engram.py`'s `build_compressed_token_map`.
pub fn build_compressed_token_map_from_tokenizer_json(
    tokenizer_json: &str,
) -> Result<(Vec<i32>, usize)> {
    let root: Value = serde_json::from_str(tokenizer_json).context("parsing tokenizer.json")?;
    let decoder_type = root
        .get("decoder")
        .and_then(|d| d.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let is_byte_level = decoder_type.eq_ignore_ascii_case("ByteLevel");
    let is_metaspace = decoder_type.eq_ignore_ascii_case("Metaspace");

    let mut id_to_token: HashMap<usize, (String, bool)> = HashMap::new();
    let mut max_id = 0usize;

    if let Some(vocab) = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    {
        for (tok, id_val) in vocab {
            if let Some(id) = id_val.as_u64().and_then(|v| usize::try_from(v).ok()) {
                max_id = max_id.max(id);
                id_to_token.insert(id, (tok.clone(), false));
            }
        }
    }
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok()),
                item.get("content").and_then(Value::as_str),
            ) {
                max_id = max_id.max(id);
                id_to_token.insert(id, (content.to_owned(), true));
            }
        }
    }
    ensure!(
        !id_to_token.is_empty(),
        "tokenizer.json contained neither model.vocab nor added_tokens"
    );
    let vocab_len = max_id + 1;
    let c2b = is_byte_level.then(byte_level_char_to_byte);

    let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_len);
    let mut lookup = vec![0i32; vocab_len];

    for (token_id, slot) in lookup.iter_mut().enumerate() {
        let Some((raw_tok, is_added)) = id_to_token.get(&token_id) else {
            // Unassigned slot in sparse vocab: give it a deterministic unique key.
            let key = format!("\u{e001}{token_id}");
            let next_id = i32::try_from(key_to_new.len()).expect("compressed vocab fits i32");
            let id = *key_to_new.entry(key).or_insert(next_id);
            *slot = id;
            continue;
        };
        let text = if *is_added {
            raw_tok.clone()
        } else if let Some(ref table) = c2b {
            decode_byte_level_token(raw_tok, table)
        } else if is_metaspace {
            raw_tok.replace('\u{2581}', " ")
        } else {
            raw_tok.clone()
        };

        let key = if text.contains('\u{FFFD}') {
            raw_tok.clone()
        } else {
            let normalized = normalize_engram_str(&text);
            if normalized.is_empty() {
                text
            } else {
                normalized
            }
        };

        let next_id = i32::try_from(key_to_new.len()).expect("compressed vocab fits i32");
        let new_id = *key_to_new.entry(key).or_insert(next_id);
        *slot = new_id;
    }

    Ok((lookup, key_to_new.len()))
}

/// Saves a precomputed compressed token map to `engram_token_map.bin` with `"ENGR"` header.
pub fn save_compressed_token_map_bin(
    path: &Path,
    lookup: &[i32],
    compressed_vocab_size: usize,
) -> Result<()> {
    let mut bytes = Vec::with_capacity(12 + lookup.len() * 4);
    bytes.extend_from_slice(TOKEN_MAP_MAGIC);
    bytes.extend_from_slice(&u32::try_from(lookup.len())?.to_le_bytes());
    bytes.extend_from_slice(&u32::try_from(compressed_vocab_size)?.to_le_bytes());
    for &id in lookup {
        ensure!(id >= 0, "negative compressed token id {id}");
        bytes.extend_from_slice(&id.cast_unsigned().to_le_bytes());
    }
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// Loads a precomputed `engram_token_map.bin` (supports both `"ENGR"` headered files and raw
/// packed little-endian `u32` arrays).
pub fn load_compressed_token_map_bin(path: &Path) -> Result<(Vec<i32>, usize)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() >= 12 && &bytes[..4] == TOKEN_MAP_MAGIC {
        let vocab_len = u32::from_le_bytes(bytes[4..8].try_into().expect("4B")) as usize;
        let compressed_vocab = u32::from_le_bytes(bytes[8..12].try_into().expect("4B")) as usize;
        ensure!(
            bytes.len() == 12 + vocab_len * 4,
            "{}: expected {} bytes, got {}",
            path.display(),
            12 + vocab_len * 4,
            bytes.len()
        );
        let mut lookup = Vec::with_capacity(vocab_len);
        for &chunk in bytes[12..].as_chunks::<4>().0 {
            let v = u32::from_le_bytes(chunk);
            lookup.push(i32::try_from(v).context("token map id exceeds i32")?);
        }
        return Ok((lookup, compressed_vocab));
    }
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(4),
        "{}: invalid raw token map length {}",
        path.display(),
        bytes.len()
    );
    let mut lookup = Vec::with_capacity(bytes.len() / 4);
    let mut max_id = 0usize;
    for &chunk in bytes.as_chunks::<4>().0 {
        let v = u32::from_le_bytes(chunk);
        let id = i32::try_from(v).context("token map id exceeds i32")?;
        max_id = max_id.max(v as usize);
        lookup.push(id);
    }
    Ok((lookup, max_id + 1))
}

/// Loads `(token_map, compressed_vocab_size)` from `model_dir`, preferring a cached
/// `engram_token_map.bin` if present and otherwise building directly from `tokenizer.json`.
pub fn load_or_build_compressed_token_map(model_dir: &Path) -> Result<(Vec<i32>, usize)> {
    let bin_path = model_dir.join("engram_token_map.bin");
    if bin_path.is_file() {
        return load_compressed_token_map_bin(&bin_path);
    }
    let tok_path = model_dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&tok_path)
        .with_context(|| format!("reading {}", tok_path.display()))?;
    build_compressed_token_map_from_tokenizer_json(&text)
        .with_context(|| format!("building compressed token map from {}", tok_path.display()))
}

// ---------------------------------------------------------------------------
// 4. Rolling XOR N-gram Hash State with O(1) Speculative Verify Rollback
// ---------------------------------------------------------------------------

/// Stateful per-sequence Engram n-gram hasher matching `engram.py`'s `NgramHashState` bit-for-bit,
/// plus O(1) [`Self::truncate`] for lossless speculative verify rollback.
#[derive(Debug, Clone)]
pub struct NgramHashState {
    layout: EngramLayout,
    token_map: Vec<i32>,
    pad_id: i32,
    multipliers: Vec<Vec<i64>>,
    cache: Vec<i32>,
}

impl NgramHashState {
    /// Sentinel marking a dead token (e.g. image spans) that terminates n-gram lookback.
    pub const DEAD: i32 = ENGRAM_DEAD_TOKEN;

    /// Constructs a new [`NgramHashState`] from an [`EngramLayout`], compressed token map,
    /// `compressed_vocab_size`, and raw `engram_pad_token_id` (e.g. `2`).
    pub fn new(
        layout: EngramLayout,
        token_map: Vec<i32>,
        compressed_vocab_size: usize,
        engram_pad_token_id: u32,
    ) -> Result<Self> {
        let pad_idx = engram_pad_token_id as usize;
        ensure!(
            pad_idx < token_map.len(),
            "engram_pad_token_id ({pad_idx}) out of bounds for token_map len ({})",
            token_map.len()
        );
        let pad_id = token_map[pad_idx];
        let multipliers = compute_hash_multipliers(
            &layout.layer_ids,
            layout.max_ngram_size,
            compressed_vocab_size,
        );
        Ok(Self {
            layout,
            token_map,
            pad_id,
            multipliers,
            cache: Vec::with_capacity(4096),
        })
    }

    /// Reference to the underlying [`EngramLayout`].
    #[must_use]
    pub const fn layout(&self) -> &EngramLayout {
        &self.layout
    }

    /// Compressed pad token id (`token_map[engram_pad_token_id]`).
    #[must_use]
    pub const fn pad_id(&self) -> i32 {
        self.pad_id
    }

    /// Current sequence length stored in the compressed-token cache.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cache.len()
    }

    /// Returns `true` when no tokens are currently cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Clears cached token history for a new sequence.
    pub fn reset(&mut self) {
        self.cache.clear();
    }

    /// Truncates token history back to `new_len` for O(1) lossless speculative verify rollback.
    pub fn truncate(&mut self, new_len: usize) {
        self.cache.truncate(new_len);
    }

    /// Appends `input_ids` starting at `start_pos` (truncating any speculative tail `> start_pos`)
    /// and returns per-engram-layer hash row indices shaped `[n_engram_layers][seqlen * n_hash_cols]`.
    ///
    /// When `token_mask` is `Some(mask)`, positions with `mask[t] == false` (image spans) are
    /// stored as [`Self::DEAD`] and block n-gram lookback, matching `engram.py` bit-for-bit.
    pub fn hash_tokens(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        token_mask: Option<&[bool]>,
    ) -> Result<Vec<Vec<u64>>> {
        let seqlen = input_ids.len();
        ensure!(
            start_pos <= self.cache.len(),
            "NgramHashState start_pos ({start_pos}) > cached len ({})",
            self.cache.len()
        );
        if let Some(mask) = token_mask {
            ensure!(
                mask.len() == seqlen,
                "token_mask len ({}) != input_ids len ({seqlen})",
                mask.len()
            );
        }

        // Support overwriting a speculative suffix cleanly.
        self.cache.truncate(start_pos);
        self.cache.reserve(seqlen);
        for (t, &tok) in input_ids.iter().enumerate() {
            let active = token_mask.is_none_or(|m| m[t]);
            if active {
                let idx = tok as usize;
                ensure!(
                    idx < self.token_map.len(),
                    "token id {tok} out of range for engram token_map ({})",
                    self.token_map.len()
                );
                self.cache.push(self.token_map[idx]);
            } else {
                self.cache.push(Self::DEAD);
            }
        }

        let n_layers = self.layout.layer_ids.len();
        let max_ngram = self.layout.max_ngram_size;
        let n_heads = self.layout.n_heads;
        let n_hash_cols = self.layout.n_hash_cols();

        let mut out: Vec<Vec<u64>> = (0..n_layers)
            .map(|_| Vec::with_capacity(seqlen * n_hash_cols))
            .collect();
        let mut lookback = vec![0i64; max_ngram];

        for t in 0..seqlen {
            let pos = start_pos + t;
            let mut blocked = false;
            for (shift, slot) in lookback.iter_mut().enumerate().take(max_ngram) {
                if pos < shift {
                    blocked = true;
                    *slot = i64::from(self.pad_id);
                } else {
                    let src = self.cache[pos - shift];
                    if src == Self::DEAD {
                        blocked = true;
                    }
                    *slot = i64::from(if blocked { self.pad_id } else { src });
                }
            }

            for layer_idx in 0..n_layers {
                let mults = &self.multipliers[layer_idx];
                let layer_primes = &self.layout.primes[layer_idx];
                let layer_offsets = &self.layout.offsets[layer_idx];
                let dst = &mut out[layer_idx];

                let mut rolling = lookback[0] * mults[0];
                let mut col = 0usize;
                for i in 1..max_ngram {
                    rolling ^= lookback[i] * mults[i];
                    let rolling_u64 = rolling.cast_unsigned();
                    for &p in &layer_primes[i - 1][..n_heads] {
                        dst.push((rolling_u64 % p) + layer_offsets[col]);
                        col += 1;
                    }
                }
            }
        }

        Ok(out)
    }

    /// Computes hash row indices for a single decoder `layer_id` and candidate `input_ids`
    /// starting at `start_pos` without mutating cached token history (for zero-side-effect
    /// lookahead prefetching via [`EngramDiskStore::prefetch_for_tokens`]).
    ///
    /// Returns `Ok(None)` when `layer_id` does not host an Engram module in this layout.
    pub fn peek_hashes_for_layer(
        &self,
        layer_id: usize,
        input_ids: &[u32],
        start_pos: usize,
        token_mask: Option<&[bool]>,
    ) -> Result<Option<Vec<u64>>> {
        let Some(layer_idx) = self.layout.layer_index(layer_id) else {
            return Ok(None);
        };
        let seqlen = input_ids.len();
        ensure!(
            start_pos <= self.cache.len(),
            "NgramHashState start_pos ({start_pos}) > cached len ({})",
            self.cache.len()
        );
        if let Some(mask) = token_mask {
            ensure!(
                mask.len() == seqlen,
                "token_mask len ({}) != input_ids len ({seqlen})",
                mask.len()
            );
        }

        let mut compressed_new = Vec::with_capacity(seqlen);
        for (t, &tok) in input_ids.iter().enumerate() {
            let active = token_mask.is_none_or(|m| m[t]);
            if active {
                let idx = tok as usize;
                ensure!(
                    idx < self.token_map.len(),
                    "token id {tok} out of range for engram token_map ({})",
                    self.token_map.len()
                );
                compressed_new.push(self.token_map[idx]);
            } else {
                compressed_new.push(Self::DEAD);
            }
        }

        let max_ngram = self.layout.max_ngram_size;
        let n_heads = self.layout.n_heads;
        let n_hash_cols = self.layout.n_hash_cols();
        let mults = &self.multipliers[layer_idx];
        let layer_primes = &self.layout.primes[layer_idx];
        let layer_offsets = &self.layout.offsets[layer_idx];

        let mut dst = Vec::with_capacity(seqlen * n_hash_cols);
        let mut lookback = vec![0i64; max_ngram];

        for t in 0..seqlen {
            let pos = start_pos + t;
            let mut blocked = false;
            for (shift, slot) in lookback.iter_mut().enumerate().take(max_ngram) {
                if pos < shift {
                    blocked = true;
                    *slot = i64::from(self.pad_id);
                } else {
                    let src_pos = pos - shift;
                    let src = if src_pos < start_pos {
                        self.cache[src_pos]
                    } else {
                        compressed_new[src_pos - start_pos]
                    };
                    if src == Self::DEAD {
                        blocked = true;
                    }
                    *slot = i64::from(if blocked { self.pad_id } else { src });
                }
            }

            let mut rolling = lookback[0] * mults[0];
            let mut col = 0usize;
            for i in 1..max_ngram {
                rolling ^= lookback[i] * mults[i];
                let rolling_u64 = rolling.cast_unsigned();
                for &p in &layer_primes[i - 1][..n_heads] {
                    dst.push((rolling_u64 % p) + layer_offsets[col]);
                    col += 1;
                }
            }
        }

        Ok(Some(dst))
    }
}

// ---------------------------------------------------------------------------
// 5. NVMe Disk-Offloaded Engram Store (`pread` + Striped LRU + Prefetch)
// ---------------------------------------------------------------------------

/// Parsed file & byte-offset descriptor for one Engram layer's disk-backed embedding table.
#[derive(Debug, Clone)]
pub struct EngramLayerFileInfo {
    /// Decoder layer index (e.g. `1` or `14`).
    pub layer_id: usize,
    /// Path to the `.safetensors` shard on disk.
    pub file_path: PathBuf,
    /// Absolute byte offset in `file_path` where `layers.{L}.engram.embed.weight` begins.
    pub weight_data_offset: u64,
    /// Absolute byte offset in `file_path` where `layers.{L}.engram.embed.scale` begins.
    pub scale_data_offset: u64,
    /// Total rows in the table (e.g. `384_006_168`).
    pub num_rows: u64,
    /// Logical per-row embedding dimension (`256`).
    pub head_dim: usize,
    /// Raw weight bytes per row (`128` for MXFP4, `256` for FP8).
    pub row_weight_bytes: usize,
    /// Raw UE8M0 scale bytes per row (`8` for `head_dim = 256`).
    pub row_scale_bytes: usize,
    /// `true` for MXFP4 (`E2M1` + block-32 `UE8M0`), `false` for FP8 (`E4M3` + block-32 `UE8M0`).
    pub is_mxfp4: bool,
}

impl EngramLayerFileInfo {
    /// Compact on-disk/cached bytes per row (`row_weight_bytes + row_scale_bytes`).
    #[must_use]
    pub const fn row_packed_bytes(&self) -> usize {
        self.row_weight_bytes + self.row_scale_bytes
    }
}

/// Cumulative RAM LRU cache statistics for [`EngramDiskStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    /// Cache hits (served from RAM with 0 disk `pread`s).
    pub hits: u64,
    /// Cache misses (required NVMe `pread`).
    pub misses: u64,
    /// Number of rows currently resident in RAM LRU cache.
    pub cached_rows: usize,
    /// Maximum row capacity across all cache stripes.
    pub capacity_rows: usize,
}

struct OpenLayerBacking {
    info: EngramLayerFileInfo,
    #[cfg(unix)]
    file: Arc<File>,
    #[cfg(not(unix))]
    file: Arc<Mutex<File>>,
}

impl OpenLayerBacking {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        #[cfg(unix)]
        {
            self.file.read_exact_at(buf, offset).with_context(|| {
                format!(
                    "pread {} bytes at offset {offset} from {}",
                    buf.len(),
                    self.info.file_path.display()
                )
            })
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek as _, SeekFrom};
            let mut guard = self.file.lock().expect("file mutex poisoned");
            guard.seek(SeekFrom::Start(offset))?;
            guard.read_exact(buf)?;
            Ok(())
        }
    }

    fn read_row_packed(&self, row: u64, dst: &mut [u8]) -> Result<()> {
        ensure!(
            row < self.info.num_rows,
            "engram row {row} out of range (num_rows={}) for layer {}",
            self.info.num_rows,
            self.info.layer_id
        );
        let w_bytes = self.info.row_weight_bytes;
        let s_bytes = self.info.row_scale_bytes;
        debug_assert_eq!(dst.len(), w_bytes + s_bytes);
        let w_off = self.info.weight_data_offset + row * (w_bytes as u64);
        let s_off = self.info.scale_data_offset + row * (s_bytes as u64);
        self.read_exact_at(w_off, &mut dst[..w_bytes])?;
        self.read_exact_at(s_off, &mut dst[w_bytes..])?;
        Ok(())
    }
}

/// Intrusive doubly-linked LRU cache stripe storing compact raw row bytes (`136 B` MXFP4 / `264 B` FP8).
struct LruStripe {
    capacity: usize,
    row_bytes: usize,
    index: HashMap<u64, u32>,
    keys: Vec<u64>,
    prev: Vec<u32>,
    next: Vec<u32>,
    data: Vec<u8>,
    head: u32, // MRU
    tail: u32, // LRU
}

const LRU_NONE: u32 = u32::MAX;

impl LruStripe {
    fn new(capacity: usize, row_bytes: usize) -> Self {
        Self {
            capacity,
            row_bytes,
            index: HashMap::new(),
            keys: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            data: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
        }
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    fn contains(&self, key: u64) -> bool {
        self.index.contains_key(&key)
    }

    fn move_to_head(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        let s = slot as usize;
        let p = self.prev[s];
        let n = self.next[s];
        if p != LRU_NONE {
            self.next[p as usize] = n;
        }
        if n == LRU_NONE {
            self.tail = p;
        } else {
            self.prev[n as usize] = p;
        }
        self.prev[s] = LRU_NONE;
        self.next[s] = self.head;
        if self.head != LRU_NONE {
            self.prev[self.head as usize] = slot;
        }
        self.head = slot;
        if self.tail == LRU_NONE {
            self.tail = slot;
        }
    }

    fn get_into(&mut self, key: u64, dst: &mut [u8]) -> bool {
        let Some(&slot) = self.index.get(&key) else {
            return false;
        };
        let s = slot as usize;
        let start = s * self.row_bytes;
        dst.copy_from_slice(&self.data[start..start + self.row_bytes]);
        self.move_to_head(slot);
        true
    }

    fn insert(&mut self, key: u64, src: &[u8]) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            let s = slot as usize;
            let start = s * self.row_bytes;
            self.data[start..start + self.row_bytes].copy_from_slice(src);
            self.move_to_head(slot);
            return;
        }
        if self.keys.len() < self.capacity {
            let slot = u32::try_from(self.keys.len()).expect("stripe slot fits u32");
            self.keys.push(key);
            self.prev.push(LRU_NONE);
            self.next.push(self.head);
            self.data.extend_from_slice(src);
            if self.head == LRU_NONE {
                self.tail = slot;
            } else {
                self.prev[self.head as usize] = slot;
            }
            self.head = slot;
            self.index.insert(key, slot);
        } else {
            // Evict tail slot in O(1).
            let slot = self.tail;
            let s = slot as usize;
            let old_key = self.keys[s];
            self.index.remove(&old_key);
            self.keys[s] = key;
            let start = s * self.row_bytes;
            self.data[start..start + self.row_bytes].copy_from_slice(src);
            self.index.insert(key, slot);
            self.move_to_head(slot);
        }
    }
}

#[inline]
const fn cache_key(layer_idx: usize, row: u64) -> u64 {
    ((layer_idx as u64) << 48) | (row & 0x0000_FFFF_FFFF_FFFF)
}

#[inline]
const fn stripe_for_key(key: u64) -> usize {
    let mut h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 33;
    (h as usize) & (CACHE_STRIPES - 1)
}

/// Dequantizes a single raw Engram row (`MXFP4` or `FP8` + block-32 `UE8M0`) into `out` (`bf16`).
pub fn dequant_engram_row_to_bf16(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    is_mxfp4: bool,
    out: &mut [bf16],
) {
    let n_blocks = out.len() / 32;
    if is_mxfp4 {
        for (b, &sb) in scale_bytes.iter().enumerate().take(n_blocks) {
            let sc = ue8m0_to_f32(sb);
            let qb = &weight_bytes[b * 16..(b + 1) * 16];
            let ob = &mut out[b * 32..(b + 1) * 32];
            for j in 0..16 {
                let byte = qb[j];
                ob[2 * j] = bf16::from_f32(E2M1_LUT[usize::from(byte & 0xF)] * sc);
                ob[2 * j + 1] = bf16::from_f32(E2M1_LUT[usize::from(byte >> 4)] * sc);
            }
        }
    } else {
        for (b, &sb) in scale_bytes.iter().enumerate().take(n_blocks) {
            let sc = ue8m0_to_f32(sb);
            let wb = &weight_bytes[b * 32..(b + 1) * 32];
            let ob = &mut out[b * 32..(b + 1) * 32];
            for j in 0..32 {
                ob[j] = bf16::from_f32(fp8_e4m3_to_f32(wb[j]) * sc);
            }
        }
    }
}

#[inline]
fn dequant_packed_row(info: &EngramLayerFileInfo, packed: &[u8], out: &mut [bf16]) {
    let w_bytes = info.row_weight_bytes;
    dequant_engram_row_to_bf16(&packed[..w_bytes], &packed[w_bytes..], info.is_mxfp4, out);
}

struct CacheStripe {
    lru: LruStripe,
    /// Keys currently being fetched from NVMe by a worker or foreground thread.
    /// Prevents redundant concurrent `pread`s for duplicate in-flight keys across the 8 workers.
    in_flight: HashSet<u64>,
}

struct PrefetchBatch {
    layer_idx: usize,
    rows: Vec<u64>,
    next_idx: AtomicUsize,
}

struct ForegroundBatch {
    layer_idx: usize,
    rows: Vec<u64>,
    head_dim: usize,
    w_bytes: usize,
    is_mxfp4: bool,
    out_bits: Vec<AtomicU16>,
    next_idx: AtomicUsize,
    remaining: Mutex<usize>,
    done_cv: Condvar,
    first_err: Mutex<Option<anyhow::Error>>,
}

struct WorkerQueue {
    foreground_jobs: VecDeque<Arc<ForegroundBatch>>,
    prefetch_batches: VecDeque<Arc<PrefetchBatch>>,
    in_flight_prefetch: usize,
    shutdown: bool,
}

struct EngramSharedState {
    layers: Vec<OpenLayerBacking>,
    stripes: Vec<Mutex<CacheStripe>>,
    stripe_cvs: Vec<Condvar>,
    row_packed_bytes: usize,
    max_head_dim: usize,
    capacity_rows: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    disk_reads: AtomicU64,
    foreground_active: AtomicUsize,
    queue_mu: Mutex<WorkerQueue>,
    queue_cv: Condvar,
    prefetch_done_cv: Condvar,
}

struct InFlightGuard<'a> {
    shared: &'a EngramSharedState,
    stripe_idx: usize,
    key: u64,
    active: bool,
}

impl InFlightGuard<'_> {
    fn complete_with_insert(mut self, packed: &[u8]) {
        let mut stripe = self.shared.stripes[self.stripe_idx]
            .lock()
            .expect("lru stripe poisoned");
        stripe.lru.insert(self.key, packed);
        stripe.in_flight.remove(&self.key);
        self.active = false;
        self.shared.stripe_cvs[self.stripe_idx].notify_all();
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            if let Ok(mut stripe) = self.shared.stripes[self.stripe_idx].lock() {
                stripe.in_flight.remove(&self.key);
            }
            self.shared.stripe_cvs[self.stripe_idx].notify_all();
        }
    }
}

struct ForegroundActiveGuard<'a> {
    shared: &'a EngramSharedState,
    job: Arc<ForegroundBatch>,
}

impl Drop for ForegroundActiveGuard<'_> {
    fn drop(&mut self) {
        self.shared
            .foreground_active
            .fetch_sub(1, Ordering::Release);
        if let Ok(mut q) = self.shared.queue_mu.lock() {
            q.foreground_jobs.retain(|j| !Arc::ptr_eq(j, &self.job));
        }
    }
}

impl EngramSharedState {
    /// Non-blocking RAM-only probe. Returns `true` and populates `dst` on an LRU hit without
    /// waiting on in-flight disk I/O or issuing any `pread`.
    fn try_get_cached_packed(&self, layer_idx: usize, row: u64, dst: &mut [u8]) -> bool {
        let key = cache_key(layer_idx, row);
        let stripe_idx = stripe_for_key(key);
        let mut stripe = self.stripes[stripe_idx]
            .lock()
            .expect("lru stripe poisoned");
        stripe.lru.get_into(key, dst)
    }

    fn fetch_row_packed_into(&self, layer_idx: usize, row: u64, dst: &mut [u8]) -> Result<()> {
        let key = cache_key(layer_idx, row);
        let stripe_idx = stripe_for_key(key);
        let guard = {
            let mut stripe = self.stripes[stripe_idx]
                .lock()
                .expect("lru stripe poisoned");
            loop {
                if stripe.lru.get_into(key, dst) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                if stripe.in_flight.contains(&key) {
                    stripe = self.stripe_cvs[stripe_idx]
                        .wait(stripe)
                        .expect("stripe condvar poisoned");
                    continue;
                }
                stripe.in_flight.insert(key);
                break InFlightGuard {
                    shared: self,
                    stripe_idx,
                    key,
                    active: true,
                };
            }
        };
        self.misses.fetch_add(1, Ordering::Relaxed);
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
        self.layers[layer_idx].read_row_packed(row, dst)?;
        guard.complete_with_insert(dst);
        Ok(())
    }

    fn prefetch_one_row(&self, layer_idx: usize, row: u64, scratch: &mut [u8]) {
        if layer_idx >= self.layers.len() || row >= self.layers[layer_idx].info.num_rows {
            return;
        }
        let key = cache_key(layer_idx, row);
        let stripe_idx = stripe_for_key(key);
        let guard = {
            let mut stripe = self.stripes[stripe_idx]
                .lock()
                .expect("lru stripe poisoned");
            if stripe.lru.capacity == 0
                || stripe.lru.contains(key)
                || stripe.in_flight.contains(&key)
            {
                return;
            }
            stripe.in_flight.insert(key);
            InFlightGuard {
                shared: self,
                stripe_idx,
                key,
                active: true,
            }
        };
        self.disk_reads.fetch_add(1, Ordering::Relaxed);
        if self.layers[layer_idx].read_row_packed(row, scratch).is_ok() {
            guard.complete_with_insert(scratch);
        }
    }

    fn run_foreground_batch(
        &self,
        job: &ForegroundBatch,
        packed: &mut [u8],
        bf16_row: &mut [bf16],
    ) {
        let total = job.rows.len();
        let row_slice = &mut bf16_row[..job.head_dim];
        let mut done_here = 0usize;
        loop {
            let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                break;
            }
            let row = job.rows[idx];
            match self.fetch_row_packed_into(job.layer_idx, row, packed) {
                Ok(()) => {
                    dequant_engram_row_to_bf16(
                        &packed[..job.w_bytes],
                        &packed[job.w_bytes..],
                        job.is_mxfp4,
                        row_slice,
                    );
                    let dst = &job.out_bits[idx * job.head_dim..(idx + 1) * job.head_dim];
                    for (slot, &val) in dst.iter().zip(row_slice.iter()) {
                        slot.store(val.to_bits(), Ordering::Relaxed);
                    }
                }
                Err(err) => {
                    let mut err_guard = job.first_err.lock().expect("first_err mutex poisoned");
                    if err_guard.is_none() {
                        *err_guard = Some(err);
                    }
                }
            }
            done_here += 1;
        }
        if done_here > 0 {
            let mut rem = job.remaining.lock().expect("remaining mutex poisoned");
            *rem -= done_here;
            if *rem == 0 {
                job.done_cv.notify_all();
            }
        }
    }

    fn help_active_foreground(&self, scratch: &mut [u8], bf16_row: &mut [bf16]) {
        loop {
            let maybe_job = {
                let mut q = self.queue_mu.lock().expect("worker queue mutex poisoned");
                while let Some(front) = q.foreground_jobs.front() {
                    if front.next_idx.load(Ordering::Relaxed) >= front.rows.len() {
                        q.foreground_jobs.pop_front();
                    } else {
                        break;
                    }
                }
                q.foreground_jobs.front().cloned()
            };
            let Some(job) = maybe_job else {
                break;
            };
            self.run_foreground_batch(&job, scratch, bf16_row);
        }
    }

    fn worker_loop(&self) {
        enum WorkItem {
            Foreground(Arc<ForegroundBatch>),
            Prefetch(Arc<PrefetchBatch>),
            Exit,
        }
        let mut scratch = vec![0u8; self.row_packed_bytes];
        let mut bf16_row = vec![bf16::ZERO; self.max_head_dim];
        loop {
            let item = {
                let mut q = self.queue_mu.lock().expect("worker queue mutex poisoned");
                loop {
                    while let Some(front) = q.foreground_jobs.front() {
                        if front.next_idx.load(Ordering::Relaxed) >= front.rows.len() {
                            q.foreground_jobs.pop_front();
                        } else {
                            break;
                        }
                    }
                    if let Some(job) = q.foreground_jobs.front().cloned() {
                        break WorkItem::Foreground(job);
                    }
                    while let Some(front) = q.prefetch_batches.front() {
                        if front.next_idx.load(Ordering::Relaxed) >= front.rows.len() {
                            q.prefetch_batches.pop_front();
                        } else {
                            break;
                        }
                    }
                    if q.prefetch_batches.is_empty() && q.in_flight_prefetch == 0 {
                        self.prefetch_done_cv.notify_all();
                    }
                    if let Some(batch) = q.prefetch_batches.front().cloned() {
                        q.in_flight_prefetch += 1;
                        break WorkItem::Prefetch(batch);
                    }
                    if q.shutdown {
                        break WorkItem::Exit;
                    }
                    q = self
                        .queue_cv
                        .wait(q)
                        .expect("worker queue condvar poisoned");
                }
            };

            match item {
                WorkItem::Foreground(job) => {
                    self.run_foreground_batch(&job, &mut scratch, &mut bf16_row);
                }
                WorkItem::Prefetch(batch) => {
                    let total = batch.rows.len();
                    loop {
                        if self.foreground_active.load(Ordering::Acquire) > 0 {
                            self.help_active_foreground(&mut scratch, &mut bf16_row);
                        }
                        let idx = batch.next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        self.prefetch_one_row(batch.layer_idx, batch.rows[idx], &mut scratch);
                    }
                    let mut q = self.queue_mu.lock().expect("worker queue mutex poisoned");
                    q.in_flight_prefetch -= 1;
                    while let Some(front) = q.prefetch_batches.front() {
                        if front.next_idx.load(Ordering::Relaxed) >= front.rows.len() {
                            q.prefetch_batches.pop_front();
                        } else {
                            break;
                        }
                    }
                    if q.prefetch_batches.is_empty() && q.in_flight_prefetch == 0 {
                        self.prefetch_done_cv.notify_all();
                    }
                }
                WorkItem::Exit => return,
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn advise_random_access(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // POSIX_FADV_RANDOM = 1 across Linux architectures; suppresses 128 KiB kernel readahead
    // wasted on 136-byte random decode lookups.
    const POSIX_FADV_RANDOM: i32 = 1;
    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor; `offset = 0, len = 0` applies
    // the hint to the entire file; return value is best-effort and ignored on unsupported FSes.
    let _ = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM) };
}

#[cfg(not(target_os = "linux"))]
fn advise_random_access(_file: &File) {}

/// Zero-copy NVMe disk-offloaded Engram embedding store with striped RAM LRU cache and
/// persistent 8-worker async prefetch + parallel foreground miss engine.
pub struct EngramDiskStore {
    shared: Arc<EngramSharedState>,
    workers: Vec<JoinHandle<()>>,
}

impl EngramDiskStore {
    /// Inspects raw `.safetensors` headers (without mmap'ing weight data) for each `(layer_id, shard_path)`
    /// pair and opens an [`EngramDiskStore`] with the specified RAM LRU cache budget in bytes.
    pub fn open_layers(
        layer_shards: &[(usize, PathBuf)],
        cache_budget_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            !layer_shards.is_empty(),
            "EngramDiskStore requires at least one layer shard"
        );
        let mut layers = Vec::with_capacity(layer_shards.len());
        let mut max_row_packed = 0usize;
        let mut max_head_dim = 0usize;

        for (layer_id, path) in layer_shards {
            let info = parse_engram_layer_header(*layer_id, path)?;
            max_row_packed = max_row_packed.max(info.row_packed_bytes());
            max_head_dim = max_head_dim.max(info.head_dim);
            let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            advise_random_access(&file);
            layers.push(OpenLayerBacking {
                info,
                #[cfg(unix)]
                file: Arc::new(file),
                #[cfg(not(unix))]
                file: Arc::new(Mutex::new(file)),
            });
        }

        // All Engram layers share the same packed row size (e.g. 136 B for MXFP4 or 264 B for FP8).
        for layer in &layers {
            ensure!(
                layer.info.row_packed_bytes() == max_row_packed,
                "mixed Engram packed row sizes ({} vs {}) not supported in one cache pool",
                layer.info.row_packed_bytes(),
                max_row_packed
            );
        }

        let total_cap_rows = cache_budget_bytes.checked_div(max_row_packed).unwrap_or(0);
        let per_stripe = total_cap_rows / CACHE_STRIPES;
        let remainder = total_cap_rows % CACHE_STRIPES;
        let stripes: Vec<Mutex<CacheStripe>> = (0..CACHE_STRIPES)
            .map(|i| {
                let cap = per_stripe + usize::from(i < remainder);
                Mutex::new(CacheStripe {
                    lru: LruStripe::new(cap, max_row_packed),
                    in_flight: HashSet::new(),
                })
            })
            .collect();
        let stripe_cvs: Vec<Condvar> = (0..CACHE_STRIPES).map(|_| Condvar::new()).collect();

        let shared = Arc::new(EngramSharedState {
            layers,
            stripes,
            stripe_cvs,
            row_packed_bytes: max_row_packed,
            max_head_dim,
            capacity_rows: total_cap_rows,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            disk_reads: AtomicU64::new(0),
            foreground_active: AtomicUsize::new(0),
            queue_mu: Mutex::new(WorkerQueue {
                foreground_jobs: VecDeque::new(),
                prefetch_batches: VecDeque::new(),
                in_flight_prefetch: 0,
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            prefetch_done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(PREFETCH_WORKERS);
        for _ in 0..PREFETCH_WORKERS {
            let st = Arc::clone(&shared);
            workers.push(thread::spawn(move || st.worker_loop()));
        }

        Ok(Self { shared, workers })
    }

    /// Discovers Engram shards for `layer_ids` inside `model_dir` (via `model.safetensors.index.json`
    /// or scanning `.safetensors` headers) and opens an [`EngramDiskStore`].
    pub fn open_from_dir(
        model_dir: &Path,
        layer_ids: &[usize],
        cache_budget_bytes: usize,
    ) -> Result<Self> {
        let mut shard_map: HashMap<usize, PathBuf> = HashMap::new();
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
                for &layer_id in layer_ids {
                    let key = format!("layers.{layer_id}.engram.embed.weight");
                    if let Some(fname) = wm.get(&key).and_then(Value::as_str) {
                        let p = Path::new(fname);
                        let full = if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            model_dir.join(fname)
                        };
                        shard_map.insert(layer_id, full);
                    }
                }
            }
        }
        // Fallback: scan *.safetensors headers directly for any remaining layers.
        if shard_map.len() < layer_ids.len() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(model_dir)
                .with_context(|| format!("listing {}", model_dir.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
                .collect();
            files.sort();
            for path in files {
                let Ok((header, _)) = read_safetensors_header_json(&path) else {
                    continue;
                };
                for &layer_id in layer_ids {
                    if shard_map.contains_key(&layer_id) {
                        continue;
                    }
                    let key = format!("layers.{layer_id}.engram.embed.weight");
                    if header.get(&key).is_some() {
                        shard_map.insert(layer_id, path.clone());
                    }
                }
            }
        }

        let mut pairs = Vec::with_capacity(layer_ids.len());
        for &layer_id in layer_ids {
            let path = shard_map.remove(&layer_id).ok_or_else(|| {
                anyhow::anyhow!(
                    "could not locate `layers.{layer_id}.engram.embed.weight` in {}",
                    model_dir.display()
                )
            })?;
            pairs.push((layer_id, path));
        }
        Self::open_layers(&pairs, cache_budget_bytes)
    }

    /// Parsed metadata for each opened Engram layer.
    #[must_use]
    pub fn layer_infos(&self) -> Vec<EngramLayerFileInfo> {
        self.shared.layers.iter().map(|l| l.info.clone()).collect()
    }

    /// Returns the store's internal `layer_idx` for decoder `layer_id` (e.g. `1` or `14`), if opened.
    #[must_use]
    pub fn layer_index_by_id(&self, layer_id: usize) -> Option<usize> {
        self.shared
            .layers
            .iter()
            .position(|l| l.info.layer_id == layer_id)
    }

    /// Current LRU cache hit/miss and occupancy statistics.
    #[must_use]
    pub fn cache_stats(&self) -> EngramCacheStats {
        let cached_rows: usize = self
            .shared
            .stripes
            .iter()
            .map(|s| s.lock().expect("lru stripe poisoned").lru.len())
            .sum();
        EngramCacheStats {
            hits: self.shared.hits.load(Ordering::Relaxed),
            misses: self.shared.misses.load(Ordering::Relaxed),
            cached_rows,
            capacity_rows: self.shared.capacity_rows,
        }
    }

    /// Cumulative number of physical disk row reads issued across foreground fetches and prefetch workers.
    #[must_use]
    pub fn disk_reads(&self) -> u64 {
        self.shared.disk_reads.load(Ordering::Relaxed)
    }

    /// Dispatches zero-blocking background `pread` prefetching of `rows` for internal `layer_idx`
    /// across all `PREFETCH_WORKERS` (`8`) threads.
    ///
    /// For any batch with `rows.len() >= 2`, deduplicates unique row indices and sorts them by
    /// ascending file offset for NVMe elevator coalescing; per-stripe in-flight tracking ensures
    /// duplicate keys never trigger redundant disk reads across workers.
    pub fn prefetch_hashes(&self, layer_idx: usize, rows: &[u64]) {
        if rows.is_empty() || layer_idx >= self.shared.layers.len() {
            return;
        }
        let work = if rows.len() >= PREFILL_DEDUP_THRESHOLD {
            let mut u = rows.to_vec();
            u.sort_unstable();
            u.dedup();
            u
        } else {
            rows.to_vec()
        };
        let batch = Arc::new(PrefetchBatch {
            layer_idx,
            rows: work,
            next_idx: AtomicUsize::new(0),
        });
        let mut q = self
            .shared
            .queue_mu
            .lock()
            .expect("worker queue mutex poisoned");
        q.prefetch_batches.push_back(batch);
        self.shared.queue_cv.notify_all();
    }

    /// Dispatches zero-blocking background `pread` prefetching of `rows` addressed by decoder
    /// `layer_id` (e.g. `1` or `14`). No-op if `layer_id` is not hosted by this store.
    pub fn prefetch_rows(&self, layer_id: usize, rows: &[u64]) {
        if let Some(layer_idx) = self.layer_index_by_id(layer_id) {
            self.prefetch_hashes(layer_idx, rows);
        }
    }

    /// Computes Engram row hashes for candidate `input_ids` at `start_pos` without mutating
    /// `hasher` and dispatches zero-blocking background `pread` prefetching for decoder `layer_id`.
    ///
    /// No-op (`Ok(())`) if `layer_id` is not hosted by this store or not present in `hasher`.
    pub fn prefetch_for_tokens(
        &self,
        layer_id: usize,
        hasher: &NgramHashState,
        input_ids: &[u32],
        start_pos: usize,
        token_mask: Option<&[bool]>,
    ) -> Result<()> {
        let Some(layer_idx) = self.layer_index_by_id(layer_id) else {
            return Ok(());
        };
        if input_ids.is_empty() {
            return Ok(());
        }
        if let Some(rows) =
            hasher.peek_hashes_for_layer(layer_id, input_ids, start_pos, token_mask)?
        {
            self.prefetch_hashes(layer_idx, &rows);
        }
        Ok(())
    }

    /// Blocks until all queued background prefetch jobs have finished populating the RAM cache.
    pub fn wait_prefetch(&self) {
        let mut q = self
            .shared
            .queue_mu
            .lock()
            .expect("worker queue mutex poisoned");
        while !q.prefetch_batches.is_empty() || q.in_flight_prefetch > 0 {
            q = self
                .shared
                .prefetch_done_cv
                .wait(q)
                .expect("prefetch done condvar poisoned");
        }
    }

    /// Fetches and dequantizes `rows` for `layer_idx` into `out` (`rows.len() * head_dim` BF16 values).
    ///
    /// For any batch with `rows.len() >= 2`, deduplicates unique rows, sorts by ascending file
    /// offset for NVMe elevator coalescing, serves RAM LRU hits immediately with zero disk I/O
    /// or thread wakeups, and parallelizes any `>= 2` cache misses across the persistent
    /// `PREFETCH_WORKERS` (`8`) thread pool + caller thread before scattering back in original
    /// order.
    pub fn fetch_rows_bf16(&self, layer_idx: usize, rows: &[u64], out: &mut [bf16]) -> Result<()> {
        ensure!(
            layer_idx < self.shared.layers.len(),
            "engram layer_idx ({layer_idx}) out of range ({})",
            self.shared.layers.len()
        );
        let info = &self.shared.layers[layer_idx].info;
        let head_dim = info.head_dim;
        ensure!(
            out.len() == rows.len() * head_dim,
            "output BF16 slice len ({}) != rows.len() * head_dim ({})",
            out.len(),
            rows.len() * head_dim
        );
        if rows.is_empty() {
            return Ok(());
        }

        let mut packed = vec![0u8; self.shared.row_packed_bytes];
        if rows.len() < PREFILL_DEDUP_THRESHOLD {
            for (i, &row) in rows.iter().enumerate() {
                self.shared
                    .fetch_row_packed_into(layer_idx, row, &mut packed)?;
                dequant_packed_row(info, &packed, &mut out[i * head_dim..(i + 1) * head_dim]);
            }
            return Ok(());
        }

        let mut unique_rows = rows.to_vec();
        unique_rows.sort_unstable();
        unique_rows.dedup();
        if let Some(&max_row) = unique_rows.last() {
            ensure!(
                max_row < info.num_rows,
                "engram row {max_row} out of range (num_rows={}) for layer {}",
                info.num_rows,
                info.layer_id
            );
        }

        let mut unique_bf16 = vec![bf16::ZERO; unique_rows.len() * head_dim];
        let mut missed_rows = Vec::new();
        let mut missed_u_idxs = Vec::new();
        let mut local_hits = 0u64;

        // Fast RAM-only probe: cache hits perform 0 disk I/O and 0 worker wakeups.
        for (u_idx, &row) in unique_rows.iter().enumerate() {
            if self
                .shared
                .try_get_cached_packed(layer_idx, row, &mut packed)
            {
                local_hits += 1;
                dequant_packed_row(
                    info,
                    &packed,
                    &mut unique_bf16[u_idx * head_dim..(u_idx + 1) * head_dim],
                );
            } else {
                missed_rows.push(row);
                missed_u_idxs.push(u_idx);
            }
        }
        if local_hits > 0 {
            self.shared.hits.fetch_add(local_hits, Ordering::Relaxed);
        }

        match missed_rows.len() {
            0 => {}
            1 => {
                let u_idx = missed_u_idxs[0];
                self.shared
                    .fetch_row_packed_into(layer_idx, missed_rows[0], &mut packed)?;
                dequant_packed_row(
                    info,
                    &packed,
                    &mut unique_bf16[u_idx * head_dim..(u_idx + 1) * head_dim],
                );
            }
            _ => {
                self.fetch_missed_rows_parallel(
                    layer_idx,
                    missed_rows,
                    &missed_u_idxs,
                    info,
                    &mut packed,
                    &mut unique_bf16,
                )?;
            }
        }

        for (i, &row) in rows.iter().enumerate() {
            let u_idx = unique_rows
                .binary_search(&row)
                .expect("row present in deduplicated list");
            out[i * head_dim..(i + 1) * head_dim]
                .copy_from_slice(&unique_bf16[u_idx * head_dim..(u_idx + 1) * head_dim]);
        }
        Ok(())
    }

    fn fetch_missed_rows_parallel(
        &self,
        layer_idx: usize,
        missed_rows: Vec<u64>,
        missed_u_idxs: &[usize],
        info: &EngramLayerFileInfo,
        packed: &mut [u8],
        unique_bf16: &mut [bf16],
    ) -> Result<()> {
        let head_dim = info.head_dim;
        let n_miss = missed_rows.len();
        // `missed_rows` preserves strictly ascending file-offset order from `unique_rows`.
        let out_bits: Vec<AtomicU16> = (0..n_miss * head_dim).map(|_| AtomicU16::new(0)).collect();
        let job = Arc::new(ForegroundBatch {
            layer_idx,
            rows: missed_rows,
            head_dim,
            w_bytes: info.row_weight_bytes,
            is_mxfp4: info.is_mxfp4,
            out_bits,
            next_idx: AtomicUsize::new(0),
            remaining: Mutex::new(n_miss),
            done_cv: Condvar::new(),
            first_err: Mutex::new(None),
        });

        self.shared
            .foreground_active
            .fetch_add(1, Ordering::Release);
        let _active_guard = ForegroundActiveGuard {
            shared: &self.shared,
            job: Arc::clone(&job),
        };
        {
            let mut q = self
                .shared
                .queue_mu
                .lock()
                .expect("worker queue mutex poisoned");
            q.foreground_jobs.push_back(Arc::clone(&job));
            self.shared.queue_cv.notify_all();
        }

        // Caller thread participates directly so progress never stalls on worker wakeups.
        let mut bf16_row = vec![bf16::ZERO; head_dim];
        self.shared
            .run_foreground_batch(&job, packed, &mut bf16_row);

        // Wait for any remaining in-flight rows being completed by pool workers.
        {
            let mut rem = job.remaining.lock().expect("remaining mutex poisoned");
            while *rem > 0 {
                rem = job
                    .done_cv
                    .wait(rem)
                    .expect("foreground done condvar poisoned");
            }
        }
        if let Some(err) = job
            .first_err
            .lock()
            .expect("first_err mutex poisoned")
            .take()
        {
            return Err(err);
        }

        for (m_idx, &u_idx) in missed_u_idxs.iter().enumerate() {
            let src = &job.out_bits[m_idx * head_dim..(m_idx + 1) * head_dim];
            let dst = &mut unique_bf16[u_idx * head_dim..(u_idx + 1) * head_dim];
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = bf16::from_bits(s.load(Ordering::Relaxed));
            }
        }
        Ok(())
    }

    /// Allocates and returns a dequantized BF16 buffer of length `rows.len() * head_dim`.
    pub fn fetch_rows_bf16_vec(&self, layer_idx: usize, rows: &[u64]) -> Result<Vec<bf16>> {
        ensure!(
            layer_idx < self.shared.layers.len(),
            "engram layer_idx ({layer_idx}) out of range ({})",
            self.shared.layers.len()
        );
        let head_dim = self.shared.layers[layer_idx].info.head_dim;
        let mut out = vec![bf16::ZERO; rows.len() * head_dim];
        self.fetch_rows_bf16(layer_idx, rows, &mut out)?;
        Ok(out)
    }
}

impl Drop for EngramDiskStore {
    fn drop(&mut self) {
        {
            let mut q = self
                .shared
                .queue_mu
                .lock()
                .expect("worker queue mutex poisoned");
            q.shutdown = true;
            self.shared.queue_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Reads ONLY the JSON header of a `.safetensors` file (no mmap, no tensor data read) and returns
/// `(header_json_object, data_base_offset = 8 + header_len)`.
pub fn read_safetensors_header_json(path: &Path) -> Result<(serde_json::Map<String, Value>, u64)> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("reading safetensors header length of {}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len <= 512 * 1024 * 1024,
        "{}: implausible safetensors header length {header_len}",
        path.display()
    );
    let mut header_bytes = vec![0u8; usize::try_from(header_len)?];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("reading safetensors header of {}", path.display()))?;
    let parsed: Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("parsing safetensors header JSON of {}", path.display()))?;
    let obj = parsed.as_object().cloned().ok_or_else(|| {
        anyhow::anyhow!("{}: safetensors header is not an object", path.display())
    })?;
    Ok((obj, 8 + header_len))
}

fn parse_engram_layer_header(layer_id: usize, path: &Path) -> Result<EngramLayerFileInfo> {
    let (header, data_base) = read_safetensors_header_json(path)?;
    let w_key = format!("layers.{layer_id}.engram.embed.weight");
    let s_key = format!("layers.{layer_id}.engram.embed.scale");

    let w_entry = header
        .get(&w_key)
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing `{w_key}` in {}", path.display()))?;
    let s_entry = header
        .get(&s_key)
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing `{s_key}` in {}", path.display()))?;

    let w_shape = parse_shape_field(w_entry, &w_key)?;
    let s_shape = parse_shape_field(s_entry, &s_key)?;
    let (w_start, w_end) = parse_offsets_field(w_entry, &w_key)?;
    let (s_start, s_end) = parse_offsets_field(s_entry, &s_key)?;

    ensure!(
        w_shape.len() == 2 && s_shape.len() == 2,
        "engram `{w_key}` / `{s_key}` must be 2D (got {w_shape:?} and {s_shape:?})"
    );
    let num_rows = w_shape[0];
    ensure!(
        s_shape[0] == num_rows && num_rows > 0,
        "engram `{w_key}` rows ({num_rows}) != `{s_key}` rows ({})",
        s_shape[0]
    );
    let row_scale_bytes = usize::try_from(s_shape[1])?;
    let head_dim = row_scale_bytes * 32;
    let row_weight_bytes = usize::try_from(w_shape[1])?;

    let is_mxfp4 = if row_weight_bytes * 2 == head_dim {
        true
    } else if row_weight_bytes == head_dim {
        false
    } else {
        bail!(
            "unsupported engram weight width {row_weight_bytes} for head_dim {head_dim} (expected {} for MXFP4 or {head_dim} for FP8)",
            head_dim / 2
        );
    };

    ensure!(
        w_end - w_start == num_rows * (row_weight_bytes as u64),
        "engram `{w_key}` byte span ({}) != num_rows * row_weight_bytes ({})",
        w_end - w_start,
        num_rows * (row_weight_bytes as u64)
    );
    ensure!(
        s_end - s_start == num_rows * (row_scale_bytes as u64),
        "engram `{s_key}` byte span ({}) != num_rows * row_scale_bytes ({})",
        s_end - s_start,
        num_rows * (row_scale_bytes as u64)
    );

    Ok(EngramLayerFileInfo {
        layer_id,
        file_path: path.to_path_buf(),
        weight_data_offset: data_base + w_start,
        scale_data_offset: data_base + s_start,
        num_rows,
        head_dim,
        row_weight_bytes,
        row_scale_bytes,
        is_mxfp4,
    })
}

fn parse_shape_field(entry: &serde_json::Map<String, Value>, key: &str) -> Result<Vec<u64>> {
    entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `shape` for `{key}`"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| anyhow::anyhow!("non-integer shape dim for `{key}`"))
        })
        .collect()
}

fn parse_offsets_field(entry: &serde_json::Map<String, Value>, key: &str) -> Result<(u64, u64)> {
    let arr = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| anyhow::anyhow!("missing `data_offsets` for `{key}`"))?;
    let start = arr[0]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("invalid start offset for `{key}`"))?;
    let end = arr[1]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("invalid end offset for `{key}`"))?;
    ensure!(
        end >= start,
        "invalid data_offsets [{start}, {end}] for `{key}`"
    );
    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;

    #[test]
    fn prime_bucket_table_matches_deepseek_v41_exact_sums() {
        let layout = EngramLayout::build(
            vec![1, 14],
            4,
            16_000_000,
            8,
            256,
            &[384_006_168, 384_016_682],
        )
        .unwrap();
        assert_eq!(layout.num_embeddings, vec![384_006_168, 384_016_682]);
        assert_eq!(layout.n_hash_cols(), 24);
        assert_eq!(layout.layer_index(1), Some(0));
        assert_eq!(layout.layer_index(14), Some(1));
        assert_eq!(layout.layer_index(2), None);

        // Verify all 48 primes are distinct and prime.
        let mut all_primes = HashSet::new();
        for layer in &layout.primes {
            for per_ng in layer {
                for &p in per_ng {
                    assert!(p >= 16_000_000);
                    assert!(is_prime_u64(p));
                    assert!(all_primes.insert(p), "duplicate prime {p}");
                }
            }
        }
        assert_eq!(all_primes.len(), 48);
    }

    #[test]
    fn numpy_pcg64_hash_multipliers_match_ground_truth_bit_for_bit() {
        let compressed_vocab = 99_092usize;
        let bound = (i64::MAX / i64::try_from(compressed_vocab).unwrap()) / 2;
        assert_eq!(bound, 46_539_438_283_891);

        let mults = compute_hash_multipliers(&[1, 14], 4, compressed_vocab);
        assert_eq!(
            mults[0],
            vec![
                76_632_096_046_245,
                4_839_876_093_313,
                35_959_672_319_349,
                73_987_337_458_391,
            ]
        );
        assert_eq!(
            mults[1],
            vec![
                67_716_810_739_261,
                51_510_806_800_915,
                30_921_347_202_721,
                82_619_226_485_591,
            ]
        );
    }

    #[test]
    fn compressed_token_map_normalizes_and_roundtrips_bin() {
        // Synthetic ByteLevel tokenizer.json (`Ġ` = U+0120 maps to ASCII space 0x20).
        let tok_json = r#"{
            "decoder": { "type": "ByteLevel" },
            "model": {
                "vocab": {
                    "the": 0,
                    "ĠThe": 1,
                    "THE": 2,
                    "café": 3,
                    "cafe": 4,
                    "Ġ": 5,
                    "ĠĠ": 6,
                    "À": 7
                }
            },
            "added_tokens": [
                { "id": 8, "content": "<|pad|>", "special": true }
            ]
        }"#;
        // Note: in ByteLevel, raw UTF-8 bytes of "café" are [0x63, 0x61, 0x66, 0xc3, 0xa9];
        // let's test direct ASCII/Unicode normalization via normalize_engram_str + tokenizer.json.
        assert_eq!(normalize_engram_str(" The"), "the");
        assert_eq!(normalize_engram_str("THE"), "the");
        assert_eq!(normalize_engram_str("Café"), "cafe");
        assert_eq!(normalize_engram_str("   \t\n "), " ");
        assert_eq!(normalize_engram_str("  hello\t\nworld  "), "hello world");

        let (lookup, csize) = build_compressed_token_map_from_tokenizer_json(tok_json).unwrap();
        assert_eq!(lookup.len(), 9);
        // "the", " The", "THE" collapse to the exact same compressed id!
        assert_eq!(lookup[0], lookup[1]);
        assert_eq!(lookup[0], lookup[2]);
        // Single space " " and double space "  " both collapse to " " (preserved, not stripped!)
        assert_eq!(lookup[5], lookup[6]);
        assert_ne!(lookup[5], lookup[0]);
        assert!(csize < lookup.len());

        // Round-trip via engram_token_map.bin
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("engram_token_map.bin");
        save_compressed_token_map_bin(&bin, &lookup, csize).unwrap();
        let (loaded, loaded_csize) = load_or_build_compressed_token_map(tmp.path()).unwrap();
        assert_eq!(loaded, lookup);
        assert_eq!(loaded_csize, csize);
    }

    #[test]
    fn ngram_hash_state_rolling_xor_dead_mask_and_speculative_rollback() {
        let layout = EngramLayout::build(vec![1, 14], 4, 100, 2, 32, &[]).unwrap();
        let token_map = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut st = NgramHashState::new(layout.clone(), token_map.clone(), 8, 2).unwrap();

        // Prefill 4 tokens [1, 3, 4, 5] at start_pos=0, with token 1 masked out (image span)
        let h_prefill = st
            .hash_tokens(&[1, 3, 4, 5], 0, Some(&[true, false, true, true]))
            .unwrap();
        assert_eq!(h_prefill.len(), 2);
        assert_eq!(h_prefill[0].len(), 4 * layout.n_hash_cols());

        // Verify position 2 (tok=4) saw DEAD at pos 1, so shifts 1..3 became pad_id (= 2)!
        let mults = compute_hash_multipliers(&[1, 14], 4, 8);
        let p0 = 4i64 * mults[0][0];
        let p1 = 2i64 * mults[0][1];
        let p2 = 2i64 * mults[0][2];
        let p3 = 2i64 * mults[0][3];
        let r1 = (p0 ^ p1).cast_unsigned();
        let r2 = (p0 ^ p1 ^ p2).cast_unsigned();
        let r3 = (p0 ^ p1 ^ p2 ^ p3).cast_unsigned();
        let row2 = &h_prefill[0][2 * layout.n_hash_cols()..3 * layout.n_hash_cols()];
        assert_eq!(
            row2[0],
            (r1 % layout.primes[0][0][0]) + layout.offsets[0][0]
        );
        assert_eq!(
            row2[1],
            (r1 % layout.primes[0][0][1]) + layout.offsets[0][1]
        );
        assert_eq!(
            row2[2],
            (r2 % layout.primes[0][1][0]) + layout.offsets[0][2]
        );
        assert_eq!(
            row2[4],
            (r3 % layout.primes[0][2][0]) + layout.offsets[0][4]
        );

        // Speculative draft of 3 tokens [6, 7, 1], then rollback to len=5 (accept 1 token [6])
        let h_spec = st.hash_tokens(&[6, 7, 1], 4, None).unwrap();
        assert_eq!(st.len(), 7);
        st.truncate(5);
        assert_eq!(st.len(), 5);

        // Re-evaluating token [7] at pos 5 must match what h_spec computed for pos 5 bit-for-bit!
        let h_next = st.hash_tokens(&[7], 5, None).unwrap();
        let n_cols = layout.n_hash_cols();
        assert_eq!(&h_next[0][..n_cols], &h_spec[0][n_cols..2 * n_cols]);
        assert_eq!(&h_next[1][..n_cols], &h_spec[1][n_cols..2 * n_cols]);
    }

    fn write_synthetic_engram_shard(
        path: &Path,
        layer_id: usize,
        num_rows: usize,
        head_dim: usize,
        is_mxfp4: bool,
        weights: &[u8],
        scales: &[u8],
    ) {
        let w_key = format!("layers.{layer_id}.engram.embed.weight");
        let s_key = format!("layers.{layer_id}.engram.embed.scale");
        let w_cols = if is_mxfp4 { head_dim / 2 } else { head_dim };
        let s_cols = head_dim / 32;
        let w_dtype = if is_mxfp4 { "U8" } else { "F8_E4M3" };

        let mut hdr = serde_json::Map::new();
        hdr.insert(
            w_key,
            serde_json::json!({
                "dtype": w_dtype,
                "shape": [num_rows, w_cols],
                "data_offsets": [0, weights.len()],
            }),
        );
        hdr.insert(
            s_key,
            serde_json::json!({
                "dtype": "F8_E8M0",
                "shape": [num_rows, s_cols],
                "data_offsets": [weights.len(), weights.len() + scales.len()],
            }),
        );
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(weights).unwrap();
        f.write_all(scales).unwrap();
        f.flush().unwrap();
    }

    #[test]
    fn disk_store_pread_lru_prefetch_and_mxfp4_fp8_dequant() {
        let tmp = tempfile::tempdir().unwrap();
        let num_rows = 64usize;
        let head_dim = 64usize; // 2 blocks of 32

        // Layer 1: MXFP4 (`U8` [64, 32] + `F8_E8M0` [64, 2])
        let mut w_mxfp4 = vec![0u8; num_rows * (head_dim / 2)];
        let mut s_mxfp4 = vec![0u8; num_rows * (head_dim / 32)];
        for r in 0..num_rows {
            // Even nibble = 2 (1.0), odd nibble = 0xC (-2.0) -> byte 0xC2
            let byte = if r % 2 == 0 { 0xC2u8 } else { 0x43u8 }; // 0x43 -> 1.5, 2.0
            w_mxfp4[r * 32..(r + 1) * 32].fill(byte);
            s_mxfp4[r * 2] = 127; // 2^0 = 1.0
            s_mxfp4[r * 2 + 1] = 128; // 2^1 = 2.0
        }
        let shard1 = tmp.path().join("engram_l1.safetensors");
        write_synthetic_engram_shard(&shard1, 1, num_rows, head_dim, true, &w_mxfp4, &s_mxfp4);

        // Open with small LRU budget (32 rows across stripes)
        let store = EngramDiskStore::open_layers(&[(1, shard1.clone())], 32 * 34).unwrap();
        let infos = store.layer_infos();
        assert_eq!(infos.len(), 1);
        assert!(infos[0].is_mxfp4);
        assert_eq!(infos[0].head_dim, 64);
        assert_eq!(infos[0].row_packed_bytes(), 34);

        // First fetch -> misses on disk
        let out = store.fetch_rows_bf16_vec(0, &[0, 1]).unwrap();
        assert_eq!(out.len(), 128);
        // Row 0, block 0 (scale 1.0): 1.0, -2.0
        assert!((out[0].to_f32() - 1.0).abs() < 1e-3);
        assert!((out[1].to_f32() + 2.0).abs() < 1e-3);
        // Row 0, block 1 (scale 2.0): 2.0, -4.0
        assert!((out[32].to_f32() - 2.0).abs() < 1e-3);
        assert!((out[33].to_f32() + 4.0).abs() < 1e-3);
        // Row 1, block 0 (scale 1.0): 1.5, 2.0
        assert!((out[64].to_f32() - 1.5).abs() < 1e-3);
        assert!((out[65].to_f32() - 2.0).abs() < 1e-3);
        let st1 = store.cache_stats();
        assert_eq!(st1.misses, 2);

        // Second fetch of [0, 1] -> LRU cache hits! (with sufficient budget)
        let store_big = EngramDiskStore::open_from_dir(tmp.path(), &[1], 64 * 1024).unwrap();
        store_big.prefetch_hashes(0, &[0, 1, 2, 3, 4, 5]);
        store_big.wait_prefetch();
        let prefetched = store_big.fetch_rows_bf16_vec(0, &[0, 1, 2, 3]).unwrap();
        assert_eq!(prefetched[..128], out[..128]);
        let st_pf = store_big.cache_stats();
        assert_eq!(st_pf.hits, 4);
        assert_eq!(st_pf.misses, 0);

        // Layer 14: FP8 (`F8_E4M3` [64, 64] + `F8_E8M0` [64, 2])
        let mut w_fp8 = vec![0x38u8; num_rows * head_dim]; // 1.0
        w_fp8[1] = 0xBC; // -1.5
        let s_fp8 = vec![129u8; num_rows * (head_dim / 32)]; // 4.0
        let shard14 = tmp.path().join("engram_l14.safetensors");
        write_synthetic_engram_shard(&shard14, 14, num_rows, head_dim, false, &w_fp8, &s_fp8);

        let store_fp8 = EngramDiskStore::open_layers(&[(14, shard14)], 64 * 1024).unwrap();
        let out_fp8 = store_fp8.fetch_rows_bf16_vec(0, &[0]).unwrap();
        assert!((out_fp8[0].to_f32() - 4.0).abs() < 1e-3);
        assert!((out_fp8[1].to_f32() + 6.0).abs() < 1e-3);
    }

    #[test]
    fn prefill_dedup_sorted_fetch_matches_direct_per_row_bit_for_bit() {
        let tmp = tempfile::tempdir().unwrap();
        let num_rows = 128usize;
        let head_dim = 64usize; // 2 blocks of 32
        let mut w_mxfp4 = vec![0u8; num_rows * (head_dim / 2)];
        let mut s_mxfp4 = vec![0u8; num_rows * (head_dim / 32)];
        for r in 0..num_rows {
            for j in 0..(head_dim / 2) {
                w_mxfp4[r * (head_dim / 2) + j] =
                    ((r.wrapping_mul(17) + j.wrapping_mul(7)) & 0xFF) as u8;
            }
            s_mxfp4[r * 2] = 125 + (r % 5) as u8;
            s_mxfp4[r * 2 + 1] = 126 + (r % 4) as u8;
        }
        let shard = tmp.path().join("engram_prefill.safetensors");
        write_synthetic_engram_shard(&shard, 1, num_rows, head_dim, true, &w_mxfp4, &s_mxfp4);

        // Build an unsorted prefill batch (> 24 rows) with heavy duplicates (~3x duplication).
        let mut query_rows = Vec::with_capacity(180);
        for i in 0..180usize {
            let unique_bucket = (i * 13 + 7) % 45;
            query_rows.push(((unique_bucket * 29 + 3) % num_rows) as u64);
        }
        let mut expected_unique = query_rows.clone();
        expected_unique.sort_unstable();
        expected_unique.dedup();
        assert_eq!(expected_unique.len(), 45);

        // 1. Cold deduplicated parallel prefill fetch (with zero-capacity cache to prove
        //    deduplication works independently of LRU size AND issues exactly 45 disk reads).
        let store_dedup = EngramDiskStore::open_layers(&[(1, shard.clone())], 0).unwrap();
        let batch_out = store_dedup.fetch_rows_bf16_vec(0, &query_rows).unwrap();
        assert_eq!(
            store_dedup.cache_stats().misses,
            expected_unique.len() as u64,
            "dedup prefill should read each unique row from disk only once"
        );

        // 2. Direct per-row fetch (`len == 1`, bypassing prefill dedup path) must match bit-for-bit!
        let store_direct = EngramDiskStore::open_layers(&[(1, shard.clone())], 0).unwrap();
        let mut direct_out = Vec::with_capacity(query_rows.len() * head_dim);
        for &r in &query_rows {
            direct_out.extend_from_slice(&store_direct.fetch_rows_bf16_vec(0, &[r]).unwrap());
        }
        assert_eq!(batch_out.len(), direct_out.len());
        for (i, (a, b)) in batch_out.iter().zip(&direct_out).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at bf16 elem {i}");
        }

        // 3. Prefill prefetch_hashes deduplicates + warms cache cleanly (0 misses afterward).
        let store_pf = EngramDiskStore::open_layers(&[(1, shard)], 256 * 1024).unwrap();
        store_pf.prefetch_hashes(0, &query_rows);
        store_pf.wait_prefetch();
        let reads_after_prefetch = store_pf.disk_reads();
        assert_eq!(reads_after_prefetch, expected_unique.len() as u64);
        let cached_out = store_pf.fetch_rows_bf16_vec(0, &query_rows).unwrap();
        assert_eq!(cached_out, batch_out);
        assert_eq!(store_pf.cache_stats().misses, 0);
        assert_eq!(store_pf.cache_stats().hits, expected_unique.len() as u64);
        assert_eq!(
            store_pf.disk_reads(),
            reads_after_prefetch,
            "cache hits must issue zero disk reads"
        );
    }

    #[test]
    fn parallel_decode_m1_16_misses_and_m8_128_misses_bit_exact_and_zero_io_on_hits() {
        let tmp = tempfile::tempdir().unwrap();
        let num_rows = 256usize;
        let head_dim = 64usize; // 2 blocks of 32
        let mut w_mxfp4 = vec![0u8; num_rows * (head_dim / 2)];
        let mut s_mxfp4 = vec![0u8; num_rows * (head_dim / 32)];
        for r in 0..num_rows {
            for j in 0..(head_dim / 2) {
                w_mxfp4[r * (head_dim / 2) + j] =
                    ((r.wrapping_mul(31) ^ j.wrapping_mul(13) ^ 0x5A) & 0xFF) as u8;
            }
            s_mxfp4[r * 2] = 124 + (r % 7) as u8;
            s_mxfp4[r * 2 + 1] = 125 + (r % 6) as u8;
        }
        let shard = tmp.path().join("engram_parallel_decode.safetensors");
        write_synthetic_engram_shard(&shard, 1, num_rows, head_dim, true, &w_mxfp4, &s_mxfp4);

        // Single-threaded direct per-row oracle (1 row at a time, bypassing parallel path).
        let store_ref = EngramDiskStore::open_layers(&[(1, shard.clone())], 0).unwrap();
        let fetch_ref = |rows: &[u64]| -> Vec<bf16> {
            let mut out = Vec::with_capacity(rows.len() * head_dim);
            for &r in rows {
                out.extend_from_slice(&store_ref.fetch_rows_bf16_vec(0, &[r]).unwrap());
            }
            out
        };

        // 1. M=1 cold decode batch: 16 distinct unsorted misses (formerly <= 24 single-threaded!).
        let m1_rows: Vec<u64> = (0..16u64)
            .map(|i| ((15 - i) * 13 + 5) % num_rows as u64)
            .collect();
        let m1_ref = fetch_ref(&m1_rows);

        let store_m1 = EngramDiskStore::open_layers(&[(1, shard.clone())], 512 * 1024).unwrap();
        let m1_out = store_m1.fetch_rows_bf16_vec(0, &m1_rows).unwrap();
        assert_eq!(m1_out.len(), m1_ref.len());
        for (i, (a, b)) in m1_out.iter().zip(&m1_ref).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "M=1 bit mismatch at elem {i}");
        }
        assert_eq!(store_m1.cache_stats().misses, 16);
        assert_eq!(store_m1.disk_reads(), 16);

        // Repeat M=1 fetch -> 100% cache hit, zero disk I/O!
        let m1_hit = store_m1.fetch_rows_bf16_vec(0, &m1_rows).unwrap();
        assert_eq!(m1_hit, m1_ref);
        assert_eq!(store_m1.cache_stats().hits, 16);
        assert_eq!(store_m1.cache_stats().misses, 16);
        assert_eq!(
            store_m1.disk_reads(),
            16,
            "M=1 cache hit must do 0 disk I/O"
        );

        // 2. M=8 cold speculative verify batch: 128 distinct unsorted misses.
        let m8_rows: Vec<u64> = (0..128u64)
            .map(|i| ((127 - i) * 19 + 11) % num_rows as u64)
            .collect();
        let m8_ref = fetch_ref(&m8_rows);

        let store_m8 = EngramDiskStore::open_layers(&[(1, shard.clone())], 512 * 1024).unwrap();
        let m8_out = store_m8.fetch_rows_bf16_vec(0, &m8_rows).unwrap();
        assert_eq!(m8_out.len(), m8_ref.len());
        for (i, (a, b)) in m8_out.iter().zip(&m8_ref).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "M=8 bit mismatch at elem {i}");
        }
        assert_eq!(store_m8.cache_stats().misses, 128);
        assert_eq!(store_m8.disk_reads(), 128);

        // Repeat M=8 fetch -> 100% cache hit, zero disk I/O!
        let m8_hit = store_m8.fetch_rows_bf16_vec(0, &m8_rows).unwrap();
        assert_eq!(m8_hit, m8_ref);
        assert_eq!(store_m8.cache_stats().hits, 128);
        assert_eq!(store_m8.cache_stats().misses, 128);
        assert_eq!(
            store_m8.disk_reads(),
            128,
            "M=8 cache hit must do 0 disk I/O"
        );

        // 3. Duplicate in-flight prefetch + concurrent foreground fetch must coalesce cleanly
        //    with bit-exact output and zero redundant disk reads (disk_reads == 128).
        let store_race = EngramDiskStore::open_layers(&[(1, shard)], 512 * 1024).unwrap();
        // Queue duplicate overlapping prefetch batches across all 8 workers.
        store_race.prefetch_rows(1, &m8_rows);
        store_race.prefetch_rows(1, &m8_rows);
        // Immediately race foreground fetch against the active prefetch workers!
        let race_out = store_race.fetch_rows_bf16_vec(0, &m8_rows).unwrap();
        store_race.wait_prefetch();
        assert_eq!(race_out, m8_ref);
        assert_eq!(
            store_race.disk_reads(),
            128,
            "in-flight deduplication must prevent redundant disk reads across 8 workers"
        );
    }

    #[test]
    fn prefetch_for_tokens_is_non_mutating_and_warms_exact_rows() {
        let tmp = tempfile::tempdir().unwrap();
        let layout = EngramLayout::build(vec![1, 14], 4, 32, 2, 32, &[]).unwrap();
        let num_rows = usize::try_from(layout.num_embeddings[0]).unwrap();
        let head_dim = 32usize;
        let mut w_mxfp4 = vec![0u8; num_rows * (head_dim / 2)];
        let mut s_mxfp4 = vec![0u8; num_rows * (head_dim / 32)];
        for r in 0..num_rows {
            w_mxfp4[r * 16..(r + 1) * 16].fill(((r * 7 + 3) & 0xFF) as u8);
            s_mxfp4[r] = 127;
        }
        let shard1 = tmp.path().join("engram_l1.safetensors");
        write_synthetic_engram_shard(&shard1, 1, num_rows, head_dim, true, &w_mxfp4, &s_mxfp4);

        let token_map = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut hasher = NgramHashState::new(layout.clone(), token_map, 8, 2).unwrap();
        let _ = hasher.hash_tokens(&[1, 3, 4], 0, None).unwrap();
        let len_before = hasher.len();

        let store = EngramDiskStore::open_layers(&[(1, shard1)], 512 * 1024).unwrap();
        // Prefetch candidate tokens [5, 6] for layer 1 without mutating hasher.
        store
            .prefetch_for_tokens(1, &hasher, &[5, 6], len_before, None)
            .unwrap();
        assert_eq!(
            hasher.len(),
            len_before,
            "prefetch_for_tokens must not mutate NgramHashState"
        );
        // Prefetching an unhosted layer_id is a clean no-op.
        store
            .prefetch_for_tokens(14, &hasher, &[5, 6], len_before, None)
            .unwrap();
        store.wait_prefetch();

        let expected_hashes = hasher.hash_tokens(&[5, 6], len_before, None).unwrap();
        let mut unique = expected_hashes[0].clone();
        unique.sort_unstable();
        unique.dedup();
        let reads_before = store.disk_reads();
        assert_eq!(reads_before, unique.len() as u64);

        let _out = store.fetch_rows_bf16_vec(0, &expected_hashes[0]).unwrap();
        assert_eq!(store.cache_stats().misses, 0);
        assert_eq!(store.cache_stats().hits, unique.len() as u64);
        assert_eq!(store.disk_reads(), reads_before);
    }

    #[test]
    fn parse_engram_cache_mib_handles_defaults_custom_and_invalid() {
        assert_eq!(
            parse_engram_cache_mib(None).unwrap(),
            DEFAULT_ENGRAM_CACHE_BYTES
        );
        assert_eq!(
            parse_engram_cache_mib(Some("  ")).unwrap(),
            DEFAULT_ENGRAM_CACHE_BYTES
        );
        assert_eq!(parse_engram_cache_mib(Some("0")).unwrap(), 0);
        assert_eq!(
            parse_engram_cache_mib(Some("10240")).unwrap(),
            10 * 1024 * 1024 * 1024
        );
        assert!(parse_engram_cache_mib(Some("-1")).is_err());
        assert!(parse_engram_cache_mib(Some("abc")).is_err());
    }
}
