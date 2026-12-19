//! L2-resident compact FP8 / INT8 / NVFP4 draft LM head (`32,768` base BPE tokens + up to `512`
//! dynamic special/context tokens) for Qwen 4 DFlash 2 drafting.

use std::{collections::HashSet, sync::Arc};

use anyhow::ensure;
use cudarc::driver::{CudaSlice, CudaStream};

use super::weights::Qwen4DenseMatrix;

/// Base L2-resident vocabulary rows kept in the compact DFlash 2 draft head
/// (~64 MiB in FP8, ~36 MiB in NVFP4).
const DFLASH2_BASE_VOCAB: usize = 32_768;

/// Maximum per-sequence supplementary rows (`id >= DFLASH2_BASE_VOCAB`) appended to the compact
/// draft head (special tokens + prompt/generated rare tokens).
const DFLASH2_SUPP_MAX: usize = 512;

/// Total rows allocated in the compact DFlash 2 draft head (`33,280` rows: ~65 MiB FP8,
/// ~36.7 MiB NVFP4).
pub(super) const DFLASH2_COMPACT_CAP: usize = DFLASH2_BASE_VOCAB + DFLASH2_SUPP_MAX;

/// Qwen 4 special token ID range always seeded into the compact draft head supplement.
const QWEN4_SPECIAL_START: u32 = 248_044;
const QWEN4_SPECIAL_END: u32 = 248_078;

/// L2-resident compact FP8, INT8, or NVFP4 draft head (`32,768` base BPE tokens + up to `512`
/// dynamic special/context tokens). Only used during drafting; target verify always evaluates the
/// full exact vocabulary so target output distributions are 100% unchanged.
pub(super) struct CompactDraftHead {
    pub(super) head: Qwen4DenseMatrix,
    pub(super) map_dev: CudaSlice<i32>,
    pub(super) count_dev: CudaSlice<i32>,
    supp_set: HashSet<u32>,
    supp_len: usize,
    base_vocab: usize,
    pub(super) cap: usize,
    vocab_size: usize,
}

impl CompactDraftHead {
    pub(super) fn try_new(
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        vocab_size: usize,
    ) -> anyhow::Result<Option<Self>> {
        let base_vocab = DFLASH2_BASE_VOCAB;
        let cap = DFLASH2_COMPACT_CAP;
        ensure!(
            lm_head.rows() >= vocab_size,
            "compact draft head lm_head.rows={} < vocab_size={vocab_size}",
            lm_head.rows()
        );
        let Some(mut head) = lm_head.alloc_empty_compact(stream, cap)? else {
            return Ok(None);
        };
        head.copy_rows_from(stream, lm_head, 0, 0, base_vocab)?;

        let mut map_host = vec![0i32; cap];
        for (i, slot) in map_host.iter_mut().take(base_vocab).enumerate() {
            *slot = i32::try_from(i)?;
        }
        let map_dev = stream.clone_htod(&map_host)?;
        let count_dev = stream.clone_htod(&[i32::try_from(base_vocab)?])?;
        let mut me = Self {
            head,
            map_dev,
            count_dev,
            supp_set: HashSet::with_capacity(DFLASH2_SUPP_MAX),
            supp_len: 0,
            base_vocab,
            cap,
            vocab_size,
        };
        me.seed_specials(stream, lm_head)?;
        Ok(Some(me))
    }

    fn seed_specials(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<()> {
        let end = QWEN4_SPECIAL_END.min(u32::try_from(self.vocab_size)?);
        let specials: Vec<u32> = (QWEN4_SPECIAL_START..end).collect();
        self.note_tokens(stream, lm_head, &specials)
    }

    pub(super) fn reset(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<()> {
        self.supp_set.clear();
        self.supp_len = 0;
        stream.memcpy_htod(&[i32::try_from(self.base_vocab)?], &mut self.count_dev)?;
        self.seed_specials(stream, lm_head)
    }

    pub(super) fn note_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if self.supp_len >= DFLASH2_SUPP_MAX || !self.head.same_quant_format(lm_head) {
            return Ok(());
        }
        let base_u32 = u32::try_from(self.base_vocab)?;
        let vocab_u32 = u32::try_from(self.vocab_size)?;
        let mut added = false;
        for &tok in tokens {
            if tok < base_u32 || tok >= vocab_u32 {
                continue;
            }
            if self.supp_len >= DFLASH2_SUPP_MAX {
                break;
            }
            if !self.supp_set.insert(tok) {
                continue;
            }
            let row = self.base_vocab + self.supp_len;
            self.head
                .copy_rows_from(stream, lm_head, tok as usize, row, 1)?;
            let tok_i32 = i32::try_from(tok)?;
            stream.memcpy_htod(&[tok_i32], &mut self.map_dev.slice_mut(row..=row))?;
            self.supp_len += 1;
            added = true;
        }
        if added {
            let count = i32::try_from(self.base_vocab + self.supp_len)?;
            stream.memcpy_htod(&[count], &mut self.count_dev)?;
        }
        Ok(())
    }
}
