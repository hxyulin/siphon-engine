//! Draft constants, [`DraftOptions`], shortlist ranking loaders, and RoPE table helpers.

use anyhow::{Context as _, ensure};

use crate::{
    ops::draft::BLOCK,
    weights::{dflash2::DFLASH2_WINDOW, draft::HEAD_DIM},
};

/// Draft tokens per round: one per mask row.
pub const STEPS: usize = BLOCK - 1;
const _: () = assert!(STEPS == siphon::memory::DRAFT_STEPS);
/// Positions before the block that the local layers (0 and 2) see.
pub const WINDOW: usize = 1024;
/// Slots of the local layers' rings: the window and the block.
pub(super) const LOCAL_SLOTS: usize = WINDOW + BLOCK;
const _: () = assert!(LOCAL_SLOTS == siphon::memory::DRAFT_RING_SLOTS);
/// Slots of DFlash 2's rings: the window before the block's first row and the block.
pub(super) const DFLASH2_SLOTS: usize = DFLASH2_WINDOW + BLOCK;
const _: () = assert!(DFLASH2_SLOTS == siphon::memory::DFLASH2_RING_SLOTS);
/// RoPE base of the draft (`rope_theta` in `mtp_config`).
pub(super) const ROPE_THETA: f64 = 1e6;
/// RMSNorm epsilon of the draft (`rms_norm_eps` in `mtp_config`).
pub(super) const EPS: f32 = 1e-6;
/// Target positions one [`super::Draft::commit`] chunk projects at once.
pub(super) const COMMIT_ROWS: usize = 512;
const _: () = assert!(COMMIT_ROWS == siphon::memory::COMMIT_ROWS);

/// Ranked tokens a shortlist head keeps, as Ingine's drafter.
pub const SHORTLIST_ROWS: usize = 32768;
const _: () = assert!(SHORTLIST_ROWS == siphon::memory::SHORTLIST_ROWS);
/// Context tokens a shortlist head adds at most.
pub const CONTEXT_ROWS: usize = 16384;
const _: () = assert!(CONTEXT_ROWS == siphon::memory::SHORTLIST_CONTEXT_ROWS);
/// The first special token id; a shortlist head keeps every token from here on.
pub(super) const FIRST_SPECIAL: usize = 199_990;
const _: () = assert!(FIRST_SPECIAL == siphon::memory::FIRST_SPECIAL);
/// A shortlist head's base logits cover its rows in use rounded up to this.
pub const HEAD_BUCKET: usize = 1024;

/// Validates a configured shortlist ranked-token budget: a multiple of [`HEAD_BUCKET`] in
/// `HEAD_BUCKET..=SHORTLIST_ROWS`.
///
/// # Errors
///
/// Returns an error when the budget is outside that range or misses a bucket boundary.
pub fn validate_shortlist_rows(n: usize) -> anyhow::Result<usize> {
    ensure!(
        (HEAD_BUCKET..=SHORTLIST_ROWS).contains(&n) && n.is_multiple_of(HEAD_BUCKET),
        "draft shortlist rows must be a multiple of {HEAD_BUCKET} in {HEAD_BUCKET}..={SHORTLIST_ROWS}, not {n}"
    );
    Ok(n)
}

/// Validates a configured shortlist context-token budget: a multiple of [`HEAD_BUCKET`] in
/// `0..=CONTEXT_ROWS`.
///
/// # Errors
///
/// Returns an error when the budget exceeds [`CONTEXT_ROWS`] or misses a bucket boundary.
pub fn validate_context_rows(n: usize) -> anyhow::Result<usize> {
    ensure!(
        n <= CONTEXT_ROWS && n.is_multiple_of(HEAD_BUCKET),
        "draft context rows must be a multiple of {HEAD_BUCKET} in 0..={CONTEXT_ROWS}, not {n}"
    );
    Ok(n)
}

/// Approximations of the draft. Each changes the draft's tokens and so how often the
/// target accepts them, never the target's output. The default is the exact draft.
#[derive(Clone, Debug, Default)]
#[expect(clippy::struct_excessive_bools, reason = "one flag per approximation")]
pub struct DraftOptions {
    /// FP8 copies of the block's projections and of the round's context projections.
    pub fp8_backbone: bool,
    /// NVFP4 (E2M1, Four Over Six) copies of the block's projections and of the round's
    /// context projections, mutually exclusive with [`Self::fp8_backbone`].
    pub nvfp4_backbone: bool,
    /// Base logits from an FP8 copy of the LM head (or of its shortlist rows).
    pub fp8_head: bool,
    /// Base logits from an NVFP4 copy of the LM head (or of its shortlist rows), mutually
    /// exclusive with [`Self::fp8_head`].
    pub nvfp4_head: bool,
    /// An FP8 copy of the fold weight (or of its shortlist rows).
    pub fp8_fold: bool,
    /// E4M3 global caches, 2 KiB per position and layer instead of 4 KiB, without a
    /// scale: keys are RMS-normed per head and values stay within E4M3's range.
    pub fp8_kv: bool,
    /// Token ids by rank, most frequent first: the base and Markov logits
    /// then cover only the first `shortlist_rows` (default [`SHORTLIST_ROWS`]) of them,
    /// the special tokens and up to `context_rows` (default [`CONTEXT_ROWS`]) tokens
    /// passed to [`super::Draft::note_tokens`].
    pub shortlist: Option<Vec<u32>>,
    /// Ranked tokens a shortlist head keeps (`HEAD_BUCKET..=SHORTLIST_ROWS`, multiple of
    /// [`HEAD_BUCKET`]); `None` uses [`SHORTLIST_ROWS`].
    pub shortlist_rows: Option<usize>,
    /// Context tokens a shortlist head adds at most (`0..=CONTEXT_ROWS`, multiple of
    /// [`HEAD_BUCKET`]); `None` uses [`CONTEXT_ROWS`].
    pub context_rows: Option<usize>,
}

impl DraftOptions {
    /// The three FP8 approximations without a shortlist.
    #[must_use]
    pub fn fp8() -> Self {
        Self {
            fp8_backbone: true,
            fp8_head: true,
            fp8_fold: true,
            fp8_kv: true,
            ..Self::default()
        }
    }

    /// Every approximation, with the shortlist ranked by [`counted_ranking`]: the draft
    /// speculation uses unless told otherwise.
    #[must_use]
    pub fn fast() -> Self {
        Self {
            shortlist: Some(counted_ranking()),
            ..Self::fp8()
        }
    }

    /// Like [`Self::fast`], with NVFP4 backbone weights and FP8 head weights.
    #[must_use]
    pub fn fast_nvfp4_backbone() -> Self {
        Self {
            fp8_backbone: false,
            nvfp4_backbone: true,
            ..Self::fast()
        }
    }

    /// Like [`Self::fast`], with NVFP4 backbone and NVFP4 head weights.
    #[must_use]
    pub fn fast_nvfp4() -> Self {
        Self {
            fp8_backbone: false,
            nvfp4_backbone: true,
            fp8_head: false,
            nvfp4_head: true,
            ..Self::fast()
        }
    }

    /// Applies `--draft-weights auto|bf16|fp8|nvfp4|nvfp4-backbone` on top of the parsed
    /// variant. `auto` leaves the variant untouched (the default).
    pub fn apply_draft_weights(&mut self, mode: &str) -> anyhow::Result<()> {
        let (fb, nb, fh, nh) = match mode {
            "auto" => return Ok(()),
            "bf16" => (false, false, self.fp8_head, false),
            "fp8" => (true, false, true, false),
            "nvfp4-backbone" => (false, true, true, false),
            "nvfp4" => (false, true, false, true),
            _ => anyhow::bail!(
                "unknown --draft-weights {mode:?}; expected auto, bf16, fp8, nvfp4 or nvfp4-backbone"
            ),
        };
        self.fp8_backbone = fb;
        self.nvfp4_backbone = nb;
        self.fp8_head = fh;
        self.nvfp4_head = nh;
        Ok(())
    }

    /// Applies optional shortlist ranked-token and context-token budgets after validating
    /// them against [`HEAD_BUCKET`], [`SHORTLIST_ROWS`] and [`CONTEXT_ROWS`].
    pub fn with_shortlist_budget(
        mut self,
        shortlist_rows: Option<usize>,
        context_rows: Option<usize>,
    ) -> anyhow::Result<Self> {
        if let Some(n) = shortlist_rows {
            self.shortlist_rows = Some(validate_shortlist_rows(n)?);
        }
        if let Some(n) = context_rows {
            self.context_rows = Some(validate_context_rows(n)?);
        }
        Ok(self)
    }

    /// The options of a variant `spec`: `exact`, `fp8` ([`Self::fp8`]), `fast`
    /// ([`Self::fast`]), `fast-nvfp4-backbone`, `fast-nvfp4`, or a `+`-joined set of
    /// `fp8-backbone`, `nvfp4-backbone`, `fp8-head`, `nvfp4-head`, `fp8-fold`, `fp8-kv`,
    /// `shortlist`, `shortlist=<N>` and `context=<N>`.
    pub fn parse(spec: &str, ranking: Option<&[u32]>) -> anyhow::Result<Self> {
        let mut options = Self::default();
        for part in spec.split('+') {
            match part {
                "exact" => options = Self::default(),
                "fp8" | "fast" | "fast-nvfp4-backbone" | "fast-nvfp4" => {
                    options = match part {
                        "fp8" => Self::fp8(),
                        "fast" => Self::fast(),
                        "fast-nvfp4-backbone" => Self::fast_nvfp4_backbone(),
                        _ => Self::fast_nvfp4(),
                    };
                    if let Some(r) = ranking {
                        options.shortlist = Some(r.to_vec());
                    }
                }
                "fp8-backbone" => (options.fp8_backbone, options.nvfp4_backbone) = (true, false),
                "nvfp4-backbone" => (options.fp8_backbone, options.nvfp4_backbone) = (false, true),
                "fp8-head" => (options.fp8_head, options.nvfp4_head) = (true, false),
                "nvfp4-head" => (options.fp8_head, options.nvfp4_head) = (false, true),
                "fp8-fold" => options.fp8_fold = true,
                "fp8-kv" => options.fp8_kv = true,
                "shortlist" => {
                    options.shortlist = Some(ranking.map_or_else(counted_ranking, <[u32]>::to_vec));
                }
                other => {
                    if let Some(v) = other.strip_prefix("shortlist=") {
                        let n: usize = v
                            .parse()
                            .with_context(|| format!("bad shortlist size {v:?}"))?;
                        options.shortlist_rows = Some(validate_shortlist_rows(n)?);
                        options.shortlist =
                            Some(ranking.map_or_else(counted_ranking, <[u32]>::to_vec));
                    } else if let Some(v) = other.strip_prefix("context=") {
                        let n: usize = v
                            .parse()
                            .with_context(|| format!("bad context size {v:?}"))?;
                        options.context_rows = Some(validate_context_rows(n)?);
                    } else {
                        anyhow::bail!("unknown draft variant part {other:?}");
                    }
                }
            }
        }
        Ok(options)
    }

    /// The approximations as a memory plan counts them.
    #[must_use]
    pub fn approx(&self) -> siphon::memory::DraftApprox {
        siphon::memory::DraftApprox {
            fp8_backbone: self.fp8_backbone,
            nvfp4_backbone: self.nvfp4_backbone,
            fp8_head: self.fp8_head,
            nvfp4_head: self.nvfp4_head,
            fp8_fold: self.fp8_fold,
            fp8_kv: self.fp8_kv,
            shortlist: self.shortlist.is_some(),
        }
    }
}

/// The [`SHORTLIST_ROWS`] tokens the target generated most often, most frequent first, a
/// ranking for [`DraftOptions::shortlist`].
#[must_use]
pub fn counted_ranking() -> Vec<u32> {
    let ranking = ranking_from_bytes(include_bytes!("../../data/shortlist.bin"));
    debug_assert_eq!(ranking.len(), SHORTLIST_ROWS);
    ranking
}

/// Reads a token ranking for [`DraftOptions::shortlist`]: little-endian u32 token ids,
/// most frequent first, as [`counted_ranking`]'s file or Ingine's `draft_shortlist.bin`.
///
/// # Errors
///
/// Returns an error if the file cannot be read or ends with a partial token ID.
pub fn read_ranking(path: &std::path::Path) -> anyhow::Result<Vec<u32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(bytes.len() % 4 == 0, "the ranking is not whole u32s");
    Ok(ranking_from_bytes(&bytes))
}

fn ranking_from_bytes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// The RoPE frequencies `1 / theta^(2i/128)` of the bundled draft (theta 1e6) as vLLM's
/// F32 table builds them: a correctly rounded power, then a correctly rounded reciprocal.
#[must_use]
pub fn rope_inv_freq() -> Vec<f32> {
    rope_inv_freq_theta(ROPE_THETA)
}

/// [`rope_inv_freq`] for the base `theta`.
#[must_use]
pub fn rope_inv_freq_theta(theta: f64) -> Vec<f32> {
    (0..HEAD_DIM / 2)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "i is below 64")]
            let exponent = (2 * i) as f64 / HEAD_DIM as f64;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "rounding the power to F32 is the intent"
            )]
            let power = theta.powf(exponent) as f32;
            1.0 / power
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortlist_budget_validation() {
        assert_eq!(validate_shortlist_rows(HEAD_BUCKET).unwrap(), HEAD_BUCKET);
        assert_eq!(validate_shortlist_rows(8192).unwrap(), 8192);
        assert_eq!(
            validate_shortlist_rows(SHORTLIST_ROWS).unwrap(),
            SHORTLIST_ROWS
        );
        for bad in [0, 512, 8193, SHORTLIST_ROWS + HEAD_BUCKET] {
            assert!(validate_shortlist_rows(bad).is_err());
        }
        assert_eq!(validate_context_rows(0).unwrap(), 0);
        assert_eq!(validate_context_rows(4096).unwrap(), 4096);
        assert_eq!(validate_context_rows(CONTEXT_ROWS).unwrap(), CONTEXT_ROWS);
        for bad in [512, CONTEXT_ROWS + HEAD_BUCKET] {
            assert!(validate_context_rows(bad).is_err());
        }
    }

    #[test]
    fn parse_shortlist_and_context_specs() {
        let fast = DraftOptions::parse("fast", None).unwrap();
        assert!(fast.shortlist.is_some());
        assert_eq!(fast.shortlist_rows, None);
        assert_eq!(fast.context_rows, None);

        let shrunk = DraftOptions::parse("fast+shortlist=8192+context=4096", None).unwrap();
        assert!(shrunk.fp8_backbone && shrunk.fp8_head && shrunk.fp8_fold && shrunk.fp8_kv);
        assert!(shrunk.shortlist.is_some());
        assert_eq!(shrunk.shortlist_rows, Some(8192));
        assert_eq!(shrunk.context_rows, Some(4096));

        let custom = DraftOptions::parse("shortlist=16384+context=0", Some(&[1, 2, 3])).unwrap();
        assert_eq!(custom.shortlist.as_deref(), Some(&[1, 2, 3][..]));
        assert_eq!(custom.shortlist_rows, Some(16384));
        assert_eq!(custom.context_rows, Some(0));

        let overridden = fast.with_shortlist_budget(Some(8192), Some(0)).unwrap();
        assert_eq!(overridden.shortlist_rows, Some(8192));
        assert_eq!(overridden.context_rows, Some(0));

        for bad in [
            "fast+shortlist=1000",
            "fast+context=1000",
            "fast+shortlist=65536",
            "fast+context=32768",
        ] {
            assert!(DraftOptions::parse(bad, None).is_err());
        }
    }
}
