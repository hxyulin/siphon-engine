//! Opt-in **DoSA++ (`flash-indexer`)** sparse-indexer acceleration (Query Folding +
//! Neighbor-Query Candidate Pooling + Exact Multi-Head Rerank) with a clean A/B toggle across
//! **DeepSeek-V4.1** (`QSA`) and **Mistral 5** (`DSA`) on both Apple Silicon Metal and NVIDIA CUDA.
//!
//! # Environment Controls
//!
//! - `SIPHON_INDEXER_DOSA=0|1|auto` (default: `0` / [`DosaIndexerMode::Off`]):
//!   - `0` / `off` / `false`: disabled (exact dense indexer).
//!   - `1` / `on` / `true` / `force`: enabled whenever `kv_len > 2 * topk && seq_len >= 4`.
//!   - `auto`: enabled when `kv_len >= 32768 && seq_len >= 32 && kv_len > 2 * topk`.
//! - `SIPHON_INDEXER_DOSA_CAND_MULT` (default: `4`, minimum `2`): candidate shortlist multiplier
//!   `M_cand = min(kv_len, max(cand_mult * topk, min_candidates))`.
//! - `SIPHON_INDEXER_DOSA_TILE_G` (default: `32`, clamped `1..=32`): query-tile size `G` for
//!   neighbor-query candidate pooling.

use std::collections::HashSet;

use half::bf16;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod cuda;
#[cfg(target_os = "macos")]
pub mod metal;

/// Environment variable selecting the DoSA++ A/B mode (`0` | `1` | `auto`).
pub const ENV_INDEXER_DOSA: &str = "SIPHON_INDEXER_DOSA";
/// Environment variable overriding the candidate shortlist multiplier (default `4`).
pub const ENV_INDEXER_DOSA_CAND_MULT: &str = "SIPHON_INDEXER_DOSA_CAND_MULT";
/// Environment variable overriding the query tile size `G` (default `32`, clamped `1..=32`).
pub const ENV_INDEXER_DOSA_TILE_G: &str = "SIPHON_INDEXER_DOSA_TILE_G";

/// Default candidate shortlist multiplier (`M_cand = min(kv_len, max(4 * topk, 2048))`).
pub const DEFAULT_DOSA_CAND_MULT: usize = 4;
/// Default query tile size `G` for neighbor-query pooling.
pub const DEFAULT_DOSA_TILE_G: usize = 32;
/// Maximum supported query tile size `G` (matches `s_q[64 * 128]` shared-memory tile for 2-fold Q).
pub const MAX_DOSA_TILE_G: usize = 32;
/// Minimum `kv_len` at which [`DosaIndexerMode::Auto`] activates DoSA++.
pub const DEFAULT_DOSA_AUTO_MIN_KV_LEN: usize = 32_768;
/// Minimum `seq_len` at which [`DosaIndexerMode::Auto`] activates DoSA++.
pub const DEFAULT_DOSA_AUTO_MIN_SEQ_LEN: usize = 32;
/// Minimum candidate shortlist floor in production (`2048`).
pub const DEFAULT_DOSA_MIN_CANDIDATES: usize = 2048;

/// Operating mode for the opt-in DoSA++ sparse indexer (`SIPHON_INDEXER_DOSA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DosaIndexerMode {
    /// Disabled (default): always run exact dense indexer scoring.
    #[default]
    Off,
    /// Forced on whenever `kv_len > 2 * topk && seq_len >= 4`.
    Force,
    /// Automatic long-context activation (`kv_len >= 32768 && seq_len >= 32`).
    Auto,
}

impl DosaIndexerMode {
    /// Parses a mode token (`0`/`off`/`false`, `1`/`on`/`true`/`force`, `auto`).
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" | "force" => Self::Force,
            "auto" => Self::Auto,
            _ => Self::Off,
        }
    }

    /// Reads [`ENV_INDEXER_DOSA`] from the process environment (defaults to [`Self::Off`]).
    #[must_use]
    pub fn from_env() -> Self {
        std::env::var(ENV_INDEXER_DOSA)
            .ok()
            .map_or(Self::Off, |v| Self::parse(&v))
    }
}

/// Runtime configuration for DoSA++ sparse-indexer acceleration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DosaIndexerConfig {
    /// A/B toggle mode (`Off` by default).
    pub mode: DosaIndexerMode,
    /// Shortlist multiplier (`M_cand = min(kv_len, max(cand_mult * topk, min_candidates))`).
    pub cand_mult: usize,
    /// Neighbor-query tile size `G` (`1..=32`, default `32`).
    pub tile_g: usize,
    /// Minimum `kv_len` for [`DosaIndexerMode::Auto`] (default `32768`).
    pub auto_min_kv_len: usize,
    /// Minimum `seq_len` for [`DosaIndexerMode::Auto`] (default `32`).
    pub auto_min_seq_len: usize,
    /// Minimum candidate shortlist floor (default `2048`).
    pub min_candidates: usize,
}

impl Default for DosaIndexerConfig {
    fn default() -> Self {
        Self {
            mode: DosaIndexerMode::Off,
            cand_mult: DEFAULT_DOSA_CAND_MULT,
            tile_g: DEFAULT_DOSA_TILE_G,
            auto_min_kv_len: DEFAULT_DOSA_AUTO_MIN_KV_LEN,
            auto_min_seq_len: DEFAULT_DOSA_AUTO_MIN_SEQ_LEN,
            min_candidates: DEFAULT_DOSA_MIN_CANDIDATES,
        }
    }
}

impl DosaIndexerConfig {
    /// Constructs a [`DosaIndexerConfig`] from `SIPHON_INDEXER_DOSA*` environment variables.
    #[must_use]
    pub fn from_env() -> Self {
        let mode = DosaIndexerMode::from_env();
        let cand_mult = std::env::var(ENV_INDEXER_DOSA_CAND_MULT)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_DOSA_CAND_MULT)
            .max(2);
        let tile_g = std::env::var(ENV_INDEXER_DOSA_TILE_G)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_DOSA_TILE_G)
            .clamp(1, MAX_DOSA_TILE_G);
        Self {
            mode,
            cand_mult,
            tile_g,
            ..Self::default()
        }
    }

    /// Returns `true` when DoSA++ should handle `(seq_len, kv_len, topk)`.
    #[must_use]
    pub const fn should_use(&self, seq_len: usize, kv_len: usize, topk: usize) -> bool {
        if topk == 0 || kv_len <= topk.saturating_mul(2) {
            return false;
        }
        match self.mode {
            DosaIndexerMode::Off => false,
            DosaIndexerMode::Force => seq_len >= 4,
            DosaIndexerMode::Auto => {
                kv_len >= self.auto_min_kv_len && seq_len >= self.auto_min_seq_len
            }
        }
    }

    /// Computes the pooled candidate shortlist length `M_cand` for `(kv_len, topk)`.
    #[must_use]
    pub fn m_cand(&self, kv_len: usize, topk: usize) -> usize {
        let floor = self.min_candidates.max(topk.saturating_mul(2));
        kv_len.min(self.cand_mult.saturating_mul(topk).max(floor))
    }

    /// Computes the unconditional local window size guaranteed into every tile's shortlist.
    ///
    /// Clamped to `m_cand / 2` so at least half of the shortlist remains available for long-range
    /// retrieved keys even at aggressive candidate multipliers.
    #[must_use]
    pub fn local_window(&self, topk: usize, m_cand: usize) -> usize {
        topk.min(m_cand / 2)
    }

    /// Returns whether the configuration may ever dispatch DoSA++ (i.e. `mode != Off`).
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, DosaIndexerMode::Off)
    }
}

/// Exact CPU dense sparse-indexer reference (`scores[t, s] = sum_h w[t, h] * ReLU(q[t, h] · k[s])`).
///
/// Returns `[seq_len, topk]` sorted ascending `i32` indices with `-1` sentinel padding for
/// causal rows with fewer than `topk` valid keys.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit reference geometry matching GPU sparse-indexer ABI"
)]
#[must_use]
pub fn dense_indexer_topk_cpu(
    q: &[f32],
    k: &[f32],
    weights: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    start_pos: usize,
    ratio: usize,
    topk: usize,
    force_self_key: bool,
) -> Vec<i32> {
    let ratio = ratio.max(1);
    let mut out = vec![-1i32; seq_len * topk];
    for t in 0..seq_len {
        let valid_len = ((start_pos + t + 1) / ratio).min(kv_len);
        if valid_len == 0 {
            continue;
        }
        let w_row = &weights[t * n_heads..(t + 1) * n_heads];
        let q_tok = &q[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
        let q_pos = start_pos + t;

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(valid_len);
        for s in 0..valid_len {
            let score = if force_self_key && ratio == 1 && s == q_pos {
                3.402_823e38_f32
            } else {
                let k_row = &k[s * head_dim..(s + 1) * head_dim];
                let mut total = 0.0f32;
                for (h, &wh) in w_row.iter().enumerate() {
                    let q_h = &q_tok[h * head_dim..(h + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot = q_h[d].mul_add(k_row[d], dot);
                    }
                    total = dot.max(0.0).mul_add(wh, total);
                }
                total
            };
            scored.push((s, score));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keep = valid_len.min(topk);
        let mut chosen: Vec<i32> = scored[..keep]
            .iter()
            .map(|&(idx, _)| i32::try_from(idx).expect("kv index fits i32"))
            .collect();
        chosen.sort_unstable();
        out[t * topk..t * topk + keep].copy_from_slice(&chosen);
    }
    out
}

/// CPU reference implementation of **DoSA++ (`flash-indexer`)** matching the canonical Laminar
/// Metal and CUDA kernels bit-for-algorithm:
/// 1. Stage 0: Per-query multi-head query folding (`q_fold[t] = normalize(sum_h w_eff * q[t, h])`,
///    rounded to BF16 to match GPU `q_fold` storage).
/// 2. Stage 1: Tile-pooled key screening (`screen[tile, s] = max_{t in tile} q_fold[t] · k_s`)
///    with unconditional local window `[tile_min_valid - local_window, tile_max_valid)` pinned
///    to `+FLT_MAX` and exact tile causality.
/// 3. Stage 2: Exact multi-head ReLU reranking on the `M_cand` pooled candidates (respecting exact
///    per-query causality and optional Mistral 5 self-key pinning) + sorted ascending Top-K.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "explicit 3-stage DoSA++ CPU reference matching GPU pipeline ABI"
)]
#[must_use]
pub fn dosa_indexer_topk_cpu(
    q: &[f32],
    k: &[f32],
    weights: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    start_pos: usize,
    ratio: usize,
    topk: usize,
    force_self_key: bool,
    cfg: &DosaIndexerConfig,
) -> Vec<i32> {
    let ratio = ratio.max(1);
    let tile_g = cfg.tile_g.clamp(1, MAX_DOSA_TILE_G);
    let m_cand = cfg.m_cand(kv_len, topk);
    let local_window = cfg.local_window(topk, m_cand);

    // Stage 0: Per-query 2-fold multi-head folding -> jointly L2-normalized BF16 q_fold[T, 2, D].
    let mut q_fold = vec![0.0f32; seq_len * 2 * head_dim];
    for t in 0..seq_len {
        let w_row = &weights[t * n_heads..(t + 1) * n_heads];
        let q_tok = &q[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
        let pos_sum: f32 = w_row.iter().map(|&w| w.max(0.0)).sum();
        let use_pos = pos_sum > 1e-8;
        let dst0_off = (t * 2) * head_dim;
        let dst1_off = (t * 2 + 1) * head_dim;
        let mut norm_sq = 0.0f32;
        for d in 0..head_dim {
            let mut ae = 0.0f32;
            let mut ao = 0.0f32;
            for (h, &w) in w_row.iter().enumerate() {
                let we = if use_pos { w.max(0.0) } else { w };
                let qv = q_tok[h * head_dim + d];
                if h & 1 == 0 {
                    ae = we.mul_add(qv, ae);
                } else {
                    ao = we.mul_add(qv, ao);
                }
            }
            q_fold[dst0_off + d] = ae;
            q_fold[dst1_off + d] = ao;
            norm_sq = ae.mul_add(ae, ao.mul_add(ao, norm_sq));
        }
        let inv_norm = if norm_sq > 1e-12 {
            norm_sq.sqrt().recip()
        } else {
            0.0
        };
        for v in &mut q_fold[dst0_off..dst0_off + 2 * head_dim] {
            *v = bf16::from_f32(*v * inv_norm).to_f32();
        }
    }

    let n_tiles = seq_len.div_ceil(tile_g);
    let mut out = vec![-1i32; seq_len * topk];

    for tile_id in 0..n_tiles {
        let t0 = tile_id * tile_g;
        let t1 = (t0 + tile_g).min(seq_len);
        let tile_min_valid = (start_pos + t0 + 1) / ratio;
        let tile_max_valid = ((start_pos + t1) / ratio).min(kv_len);
        if tile_max_valid == 0 {
            continue;
        }
        let local_start = tile_min_valid.saturating_sub(local_window);

        // Stage 1 + 1b: Screen keys & select M_cand candidate shortlist for this tile.
        let candidates: Vec<usize> = if tile_max_valid <= m_cand {
            (0..tile_max_valid).collect()
        } else {
            let mut screen: Vec<(usize, f32)> = Vec::with_capacity(tile_max_valid);
            for s in 0..tile_max_valid {
                let sc = if s >= local_start {
                    3.402_823e38_f32
                } else {
                    let k_row = &k[s * head_dim..(s + 1) * head_dim];
                    let mut best = -3.402_823e38_f32;
                    for t in t0..t1 {
                        let q0 = &q_fold[(t * 2) * head_dim..(t * 2 + 1) * head_dim];
                        let q1 = &q_fold[(t * 2 + 1) * head_dim..(t * 2 + 2) * head_dim];
                        let mut d0 = 0.0f32;
                        let mut d1 = 0.0f32;
                        for d in 0..head_dim {
                            d0 = q0[d].mul_add(k_row[d], d0);
                            d1 = q1[d].mul_add(k_row[d], d1);
                        }
                        let sc = if d0 > 0.0 || d1 > 0.0 {
                            d0.max(0.0) + d1.max(0.0)
                        } else {
                            d0.max(d1)
                        };
                        if sc > best {
                            best = sc;
                        }
                    }
                    best
                };
                screen.push((s, sc));
            }
            screen.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            screen[..m_cand].iter().map(|&(idx, _)| idx).collect()
        };

        // Stage 2 + 2b: Exact multi-head ReLU rerank on pooled candidates + Top-K.
        for t in t0..t1 {
            let valid_len = ((start_pos + t + 1) / ratio).min(kv_len);
            if valid_len == 0 {
                continue;
            }
            let w_row = &weights[t * n_heads..(t + 1) * n_heads];
            let q_tok = &q[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
            let q_pos = start_pos + t;

            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
            for &s in &candidates {
                if s >= valid_len {
                    continue;
                }
                let score = if force_self_key && ratio == 1 && s == q_pos {
                    3.402_823e38_f32
                } else {
                    let k_row = &k[s * head_dim..(s + 1) * head_dim];
                    let mut total = 0.0f32;
                    for (h, &wh) in w_row.iter().enumerate() {
                        let q_h = &q_tok[h * head_dim..(h + 1) * head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot = q_h[d].mul_add(k_row[d], dot);
                        }
                        total = dot.max(0.0).mul_add(wh, total);
                    }
                    total
                };
                scored.push((s, score));
            }

            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let keep = scored.len().min(topk);
            let mut chosen: Vec<i32> = scored[..keep]
                .iter()
                .map(|&(idx, _)| i32::try_from(idx).expect("kv index fits i32"))
                .collect();
            chosen.sort_unstable();
            out[t * topk..t * topk + keep].copy_from_slice(&chosen);
        }
    }
    out
}

/// Computes mean per-token Top-K recall of `approx` vs exact `reference` (ignoring `-1` sentinels).
#[must_use]
pub fn topk_recall(reference: &[i32], approx: &[i32], seq_len: usize, topk: usize) -> f64 {
    assert_eq!(reference.len(), seq_len * topk);
    assert_eq!(approx.len(), seq_len * topk);
    let mut hits = 0usize;
    let mut total = 0usize;
    for t in 0..seq_len {
        let ref_row = &reference[t * topk..(t + 1) * topk];
        let app_row = &approx[t * topk..(t + 1) * topk];
        let ref_set: HashSet<i32> = ref_row.iter().copied().filter(|&id| id >= 0).collect();
        let app_set: HashSet<i32> = app_row.iter().copied().filter(|&id| id >= 0).collect();
        total += ref_set.len();
        hits += ref_set.intersection(&app_set).count();
    }
    if total == 0 {
        1.0
    } else {
        hits as f64 / total as f64
    }
}

/// Deterministic Zipf/peaked multi-head sparse-indexer test fixture generator shared by CPU & Metal
/// recall/parity tests.
///
/// Models realistic transformer lightning-indexer geometry:
/// - Keys live on a shared topic subspace (`n_topics` cluster centroids + Gaussian residual) with
///   heavy-tailed Zipf salience amplitudes and occasional sink tokens.
/// - Queries align across heads with a mixture of 1–3 active topics plus per-head perturbations
///   and signed head weights (mostly positive, a few negative).
#[cfg(test)]
pub(crate) fn make_zipf_peaked_indexer_fixture(
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            // Uniform in [-1, 1]
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
        fn next_gauss(&mut self) -> f32 {
            // Irwin-Hall approximate N(0, 1)
            let mut s = 0.0f32;
            for _ in 0..6 {
                s += self.next_f32();
            }
            s * 0.707_106_77
        }
    }

    let mut rng = Rng(seed.max(1));
    let n_topics = 24usize;
    let mut centroids = vec![0.0f32; n_topics * head_dim];
    for c in 0..n_topics {
        let mut nsq = 0.0f32;
        for d in 0..head_dim {
            let v = rng.next_gauss();
            centroids[c * head_dim + d] = v;
            nsq += v * v;
        }
        let inv = nsq.sqrt().recip();
        for d in 0..head_dim {
            centroids[c * head_dim + d] *= inv;
        }
    }

    // Keys: heavy-tailed Zipf salience over shared topic subspaces + early sink keys (BF16).
    let mut k = vec![0.0f32; kv_len * head_dim];
    for s in 0..kv_len {
        let topic = (rng.next_u64() as usize) % n_topics;
        // Realistic Zipf power-law salience: sinks + heavy-tailed Zipf peaks over background keys.
        let r = (rng.next_u64() % 1000) as usize;
        let zipf_amp = if s < 8 {
            5.0
        } else if r < 60 {
            4.2
        } else if r < 180 {
            2.6
        } else {
            0.75
        };
        for d in 0..head_dim {
            let v = centroids[topic * head_dim + d] * zipf_amp + 0.30 * rng.next_gauss();
            k[s * head_dim + d] = bf16::from_f32(v).to_f32();
        }
    }

    // Queries + weights: neighbor queries in a tile share slowly-drifting paragraph/document
    // topics plus mild per-token/per-head variations (realistic transformer prefill correlation).
    let mut q = vec![0.0f32; seq_len * n_heads * head_dim];
    let mut weights = vec![0.0f32; seq_len * n_heads];
    let inv_scale = ((head_dim * n_heads) as f32).sqrt().recip();
    for t in 0..seq_len {
        let base_topic = (t / 32) % n_topics;
        let alt_topic = (base_topic + 5) % n_topics;
        for h in 0..n_heads {
            // 90% positive head weights, 10% mild negative suppression weights.
            let w_raw = if (h + t) % 10 == 0 {
                -0.15 - 0.1 * rng.next_f32().abs()
            } else {
                0.5 + 1.5 * rng.next_f32().abs()
            };
            weights[t * n_heads + h] = w_raw * inv_scale;
            let topic = if h < (n_heads * 7) / 8 {
                base_topic
            } else {
                alt_topic
            };
            let dst = &mut q[(t * n_heads + h) * head_dim..(t * n_heads + h + 1) * head_dim];
            for d in 0..head_dim {
                let v = centroids[topic * head_dim + d] * 2.5 + 0.35 * rng.next_gauss();
                dst[d] = bf16::from_f32(v).to_f32();
            }
        }
    }

    (q, k, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dosa_mode_parsing_and_should_use_thresholds() {
        assert_eq!(DosaIndexerMode::parse("0"), DosaIndexerMode::Off);
        assert_eq!(DosaIndexerMode::parse("off"), DosaIndexerMode::Off);
        assert_eq!(DosaIndexerMode::parse("false"), DosaIndexerMode::Off);
        assert_eq!(DosaIndexerMode::parse("1"), DosaIndexerMode::Force);
        assert_eq!(DosaIndexerMode::parse("true"), DosaIndexerMode::Force);
        assert_eq!(DosaIndexerMode::parse("force"), DosaIndexerMode::Force);
        assert_eq!(DosaIndexerMode::parse("auto"), DosaIndexerMode::Auto);
        assert_eq!(DosaIndexerMode::parse("AUTO"), DosaIndexerMode::Auto);

        let off = DosaIndexerConfig::default();
        assert_eq!(off.mode, DosaIndexerMode::Off);
        assert!(!off.should_use(64, 65_536, 512));

        let force = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            ..DosaIndexerConfig::default()
        };
        // Decode (seq_len=1) and short sequences (<4) always fall back to dense.
        assert!(!force.should_use(1, 65_536, 512));
        assert!(!force.should_use(3, 65_536, 512));
        // Short KV cache (kv_len <= 2 * topk) falls back to dense.
        assert!(!force.should_use(64, 1024, 512));
        // Causal prefill with kv_len > 2 * topk enables DoSA++.
        assert!(force.should_use(4, 1025, 512));
        assert!(force.should_use(64, 4096, 128));

        let auto = DosaIndexerConfig {
            mode: DosaIndexerMode::Auto,
            ..DosaIndexerConfig::default()
        };
        assert!(!auto.should_use(64, 16_384, 512));
        assert!(!auto.should_use(16, 65_536, 512));
        assert!(auto.should_use(32, 32_768, 512));
        assert!(auto.should_use(128, 65_536, 2048));
    }

    #[test]
    fn dosa_cpu_recall_exceeds_98_pct_on_zipf_peaked_causal_prefill() {
        let seq_len = 64;
        let kv_len = 4096;
        let start_pos = kv_len - seq_len;
        let n_heads = 32;
        let head_dim = 128;
        let topk = 128;

        let (q, k, weights) =
            make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, kv_len, 42);

        let dense = dense_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, false,
        );

        // 1. Production floor (M_cand = max(4 * topk, 2048) = 2048).
        let cfg_prod = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            ..DosaIndexerConfig::default()
        };
        let approx_prod = dosa_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, false,
            &cfg_prod,
        );
        let rec_prod = topk_recall(&dense, &approx_prod, seq_len, topk);
        assert!(
            rec_prod > 0.98,
            "DoSA++ production-floor recall {rec_prod:.4} must exceed 0.98"
        );

        // 2. Strict 4x shortlist stress test (M_cand = 4 * 128 = 512 out of 4096 = 8x compression).
        let cfg_tight = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            cand_mult: 4,
            tile_g: 32,
            min_candidates: 512,
            ..DosaIndexerConfig::default()
        };
        let approx_tight = dosa_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, false,
            &cfg_tight,
        );
        let rec_tight = topk_recall(&dense, &approx_tight, seq_len, topk);
        assert!(
            rec_tight > 0.98,
            "DoSA++ tight 4x shortlist recall {rec_tight:.4} must exceed 0.98"
        );

        // Verify strict causality & ascending ordering on every row.
        for t in 0..seq_len {
            let max_valid = i32::try_from(start_pos + t + 1).expect("pos fits i32");
            let row = &approx_tight[t * topk..(t + 1) * topk];
            for w in row.windows(2) {
                assert!(
                    w[0] >= 0 && w[0] < max_valid,
                    "causality violation at t={t}"
                );
                assert!(w[1] > w[0], "non-ascending or duplicate index at t={t}");
            }
        }
    }

    #[test]
    fn dosa_cpu_exact_when_kv_fits_in_shortlist_and_mistral5_self_key() {
        let seq_len = 16;
        let kv_len = 512;
        let start_pos = kv_len - seq_len;
        let n_heads = 4;
        let head_dim = 128;
        let topk = 64;
        let (q, k, weights) =
            make_zipf_peaked_indexer_fixture(seq_len, n_heads, head_dim, kv_len, 99);

        let dense = dense_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, true,
        );
        let cfg = DosaIndexerConfig {
            mode: DosaIndexerMode::Force,
            min_candidates: 512,
            ..DosaIndexerConfig::default()
        };
        let approx = dosa_indexer_topk_cpu(
            &q, &k, &weights, seq_len, n_heads, head_dim, kv_len, start_pos, 1, topk, true, &cfg,
        );
        // When M_cand == kv_len, recall is 100% exact and self-key is always present!
        assert_eq!(dense, approx);
        for t in 0..seq_len {
            let self_key = i32::try_from(start_pos + t).expect("pos fits i32");
            assert!(
                approx[t * topk..(t + 1) * topk].contains(&self_key),
                "Mistral 5 self-key {self_key} missing at t={t}"
            );
        }
    }
}
