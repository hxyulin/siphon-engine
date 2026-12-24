//! Compact reference logits cache (Top-256 + tail mass + exact NLL) and KL/agreement metrics.

use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read as _, Write as _},
    path::Path,
};

use anyhow::{Context as _, Result, ensure};

const REF_LOGITS_MAGIC: &[u8; 8] = b"DS41REF1";
pub(super) const DEFAULT_REF_TOP_K: usize = 256;

// ---------------------------------------------------------------------------
// Compact Reference Logits Cache (Top-256 + Tail Mass + Exact NLL)
// ---------------------------------------------------------------------------

/// Compact reference logit statistics for one next-token prediction position `t`.
#[derive(Debug, Clone)]
pub struct Dsv41RefPosition {
    /// Ground-truth next token ID `tokens[t + 1]`.
    pub target_token: u32,
    /// Exact reference negative log-likelihood `-log P_ref(target_token)`.
    pub nll: f32,
    /// Exact reference log-partition function `logsumexp(logits_ref)`.
    pub log_z: f32,
    /// Remaining probability mass outside `top_indices` (`(1 - sum_top p_ref).max(0)`).
    pub tail_prob: f32,
    /// Top-K token indices sorted by descending probability (`top_indices[0]` = argmax).
    pub top_indices: Vec<u32>,
    /// Exact reference log-probabilities `logit[idx] - log_z` corresponding to `top_indices`.
    pub top_log_probs: Vec<f32>,
}

/// Compact reference evaluation snapshot (~1 MB for 512 tokens × top-256) saved to disk on a
/// reference run and reloaded for exact `KL(P_ref || P_quant)`, `ΔPPL`, and `Top-1 / Top-5`
/// agreement against any quantized candidate.
#[derive(Debug, Clone)]
pub struct Dsv41RefLogits {
    pub vocab_size: usize,
    pub tokens: Vec<u32>,
    pub top_k: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub positions: Vec<Dsv41RefPosition>,
}

impl Dsv41RefLogits {
    /// Extracts compact top-`top_k` reference statistics from full `[seq_len * vocab_size]` logits.
    pub fn from_full_logits(
        tokens: &[u32],
        full_logits: &[f32],
        vocab_size: usize,
        top_k: usize,
    ) -> Result<Self> {
        ensure!(
            tokens.len() >= 2,
            "need at least 2 tokens to compute perplexity (got {})",
            tokens.len()
        );
        ensure!(
            full_logits.len() == tokens.len() * vocab_size,
            "full_logits len ({}) != seq_len * vocab_size ({})",
            full_logits.len(),
            tokens.len() * vocab_size
        );
        let k = top_k.max(1).min(vocab_size);
        let n_pos = tokens.len() - 1;
        let mut positions = Vec::with_capacity(n_pos);
        let mut nll_sum = 0.0_f64;

        for t in 0..n_pos {
            let row = &full_logits[t * vocab_size..(t + 1) * vocab_size];
            let target = tokens[t + 1];
            ensure!(
                (target as usize) < vocab_size,
                "target token {target} out of range for vocab_size={vocab_size}"
            );
            let log_z = logsumexp_f64(row);
            let nll = -(f64::from(row[target as usize]) - log_z);
            nll_sum += nll;

            // Select top-k indices by descending logit (tie-break by smaller index).
            let mut idx_vals: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            if k < idx_vals.len() {
                idx_vals.select_nth_unstable_by(k, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                idx_vals.truncate(k);
            }
            idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut top_indices = Vec::with_capacity(k);
            let mut top_log_probs = Vec::with_capacity(k);
            let mut top_prob_sum = 0.0_f64;
            for (idx, val) in idx_vals {
                let lp = f64::from(val) - log_z;
                top_prob_sum += lp.exp();
                top_indices.push(idx);
                top_log_probs.push(lp as f32);
            }
            let tail_prob = (1.0 - top_prob_sum).max(0.0) as f32;
            positions.push(Dsv41RefPosition {
                target_token: target,
                nll: nll as f32,
                log_z: log_z as f32,
                tail_prob,
                top_indices,
                top_log_probs,
            });
        }

        let mean_nll = nll_sum / (n_pos as f64);
        Ok(Self {
            vocab_size,
            tokens: tokens.to_vec(),
            top_k: k,
            mean_nll,
            ppl: mean_nll.exp(),
            positions,
        })
    }

    /// Saves compact binary reference logits to `path` (`~1 MB` for 512 tokens × top-256).
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("creating ref logits file {}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(REF_LOGITS_MAGIC)?;
        w.write_all(&u32::try_from(self.vocab_size)?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.top_k)?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.tokens.len())?.to_le_bytes())?;
        w.write_all(&u32::try_from(self.positions.len())?.to_le_bytes())?;
        w.write_all(&self.mean_nll.to_le_bytes())?;
        w.write_all(&self.ppl.to_le_bytes())?;
        for &tok in &self.tokens {
            w.write_all(&tok.to_le_bytes())?;
        }
        for pos in &self.positions {
            w.write_all(&pos.target_token.to_le_bytes())?;
            w.write_all(&pos.nll.to_le_bytes())?;
            w.write_all(&pos.log_z.to_le_bytes())?;
            w.write_all(&pos.tail_prob.to_le_bytes())?;
            w.write_all(&u32::try_from(pos.top_indices.len())?.to_le_bytes())?;
            for &idx in &pos.top_indices {
                w.write_all(&idx.to_le_bytes())?;
            }
            for &lp in &pos.top_log_probs {
                w.write_all(&lp.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Loads compact binary reference logits from `path`.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("opening ref logits file {}", path.display()))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(
            &magic == REF_LOGITS_MAGIC,
            "invalid ref logits magic in {} (expected DS41REF1)",
            path.display()
        );
        let next_u32 = |r: &mut BufReader<File>| -> Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let next_single = |r: &mut BufReader<File>| -> Result<f32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        };
        let next_double = |r: &mut BufReader<File>| -> Result<f64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };

        let vocab_size = next_u32(&mut r)? as usize;
        let top_k = next_u32(&mut r)? as usize;
        let num_tokens = next_u32(&mut r)? as usize;
        let num_positions = next_u32(&mut r)? as usize;
        let mean_nll = next_double(&mut r)?;
        let ppl = next_double(&mut r)?;

        let mut tokens = Vec::with_capacity(num_tokens);
        for _ in 0..num_tokens {
            tokens.push(next_u32(&mut r)?);
        }
        let mut positions = Vec::with_capacity(num_positions);
        for _ in 0..num_positions {
            let target_token = next_u32(&mut r)?;
            let nll = next_single(&mut r)?;
            let log_z = next_single(&mut r)?;
            let tail_prob = next_single(&mut r)?;
            let k = next_u32(&mut r)? as usize;
            let mut top_indices = Vec::with_capacity(k);
            for _ in 0..k {
                top_indices.push(next_u32(&mut r)?);
            }
            let mut top_log_probs = Vec::with_capacity(k);
            for _ in 0..k {
                top_log_probs.push(next_single(&mut r)?);
            }
            positions.push(Dsv41RefPosition {
                target_token,
                nll,
                log_z,
                tail_prob,
                top_indices,
                top_log_probs,
            });
        }
        Ok(Self {
            vocab_size,
            tokens,
            top_k,
            mean_nll,
            ppl,
            positions,
        })
    }
}

#[inline]
pub(super) fn logsumexp_f64(row: &[f32]) -> f64 {
    let max_v = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum_e: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
    max_v + sum_e.ln()
}

#[inline]
#[expect(
    clippy::float_cmp,
    reason = "exact bit tie-break by smaller token index"
)]
pub(super) fn argmax_u32(row: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        let iu = i as u32;
        if v > best_v || (v == best_v && iu < best_i) {
            best_v = v;
            best_i = iu;
        }
    }
    best_i
}

/// Metrics returned by comparing candidate logits against a saved [`Dsv41RefLogits`].
#[derive(Debug, Clone)]
pub struct Dsv41LogitMetrics {
    pub mean_nll: f64,
    pub ppl: f64,
    pub ref_ppl: f64,
    pub delta_ppl: f64,
    pub mean_kl: f64,
    pub max_kl: f64,
    /// Percentage of positions where `argmax(P_quant) == argmax(P_ref)`.
    pub top1_agree_pct: f64,
    /// Percentage of positions where `argmax(P_quant)` lies within the top-5 of `P_ref`.
    pub top5_agree_pct: f64,
}

/// Computes exact NLL, PPL, ΔPPL, `KL(P_ref || P_quant)` (over top-256 + tail bucket), and
/// `Top-1 / Top-5` agreement from full candidate logits against `ref_logits`.
pub fn compare_logits_against_ref(
    ref_logits: &Dsv41RefLogits,
    quant_logits: &[f32],
) -> Result<Dsv41LogitMetrics> {
    let vocab = ref_logits.vocab_size;
    let n_pos = ref_logits.positions.len();
    ensure!(
        quant_logits.len() >= n_pos * vocab,
        "quant_logits len ({}) < {} * {vocab}",
        quant_logits.len(),
        n_pos
    );

    let mut nll_sum = 0.0_f64;
    let mut kl_sum = 0.0_f64;
    let mut max_kl = 0.0_f64;
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;

    for (t, rpos) in ref_logits.positions.iter().enumerate() {
        let q_row = &quant_logits[t * vocab..(t + 1) * vocab];
        let norm_z = logsumexp_f64(q_row);
        let nll = -(f64::from(q_row[rpos.target_token as usize]) - norm_z);
        nll_sum += nll;

        let mut kl = 0.0_f64;
        let mut q_top_sum = 0.0_f64;
        for (&idx, &lp_ref_f32) in rpos.top_indices.iter().zip(&rpos.top_log_probs) {
            let lp_ref = f64::from(lp_ref_f32);
            let p_ref = lp_ref.exp();
            let cand_lp = f64::from(q_row[idx as usize]) - norm_z;
            kl += p_ref * (lp_ref - cand_lp);
            q_top_sum += cand_lp.exp();
        }
        let p_tail = f64::from(rpos.tail_prob).max(0.0);
        if p_tail > 1e-12 {
            let q_tail = (1.0 - q_top_sum).clamp(1e-30, 1.0);
            kl += p_tail * (p_tail.ln() - q_tail.ln());
        }
        // Guard tiny negative rounding noise when distributions are identical.
        let kl_clean = if kl.abs() < 1e-11 { 0.0 } else { kl.max(0.0) };
        kl_sum += kl_clean;
        max_kl = max_kl.max(kl_clean);

        let q_top1 = argmax_u32(q_row);
        if !rpos.top_indices.is_empty() && q_top1 == rpos.top_indices[0] {
            top1_hits += 1;
        }
        let top5_end = rpos.top_indices.len().min(5);
        if rpos.top_indices[..top5_end].contains(&q_top1) {
            top5_hits += 1;
        }
    }

    let mean_nll = nll_sum / (n_pos as f64);
    let ppl = mean_nll.exp();
    Ok(Dsv41LogitMetrics {
        mean_nll,
        ppl,
        ref_ppl: ref_logits.ppl,
        delta_ppl: ppl - ref_logits.ppl,
        mean_kl: kl_sum / (n_pos as f64),
        max_kl,
        top1_agree_pct: 100.0 * (top1_hits as f64) / (n_pos as f64),
        top5_agree_pct: 100.0 * (top5_hits as f64) / (n_pos as f64),
    })
}

/// Computes exact full-vocabulary `KL(P_ref || P_quant)`, `top1_agree`, and `top5_agree` for one
/// pair of logit vectors (used for drafter evaluation).
pub(super) fn exact_kl_and_top_hits(
    ref_row: &[f32],
    quant_row: &[f32],
) -> Result<(f64, bool, bool)> {
    ensure!(
        ref_row.len() == quant_row.len() && !ref_row.is_empty(),
        "logit row length mismatch ({} vs {})",
        ref_row.len(),
        quant_row.len()
    );
    let lz_p = logsumexp_f64(ref_row);
    let lz_q = logsumexp_f64(quant_row);
    let mut kl = 0.0_f64;
    for (&rp, &rq) in ref_row.iter().zip(quant_row) {
        let lp = f64::from(rp) - lz_p;
        let lq = f64::from(rq) - lz_q;
        kl += lp.exp() * (lp - lq);
    }
    let kl_clean = if kl.abs() < 1e-11 { 0.0 } else { kl.max(0.0) };

    let q_top1 = argmax_u32(quant_row);
    // Find top-5 indices of ref_row without allocating full vocab sort.
    let mut top5: [(u32, f32); 5] = [(0, f32::NEG_INFINITY); 5];
    let k_eff = ref_row.len().min(5);
    for (i, &v) in ref_row.iter().enumerate() {
        let iu = i as u32;
        if v > top5[k_eff - 1].1 {
            top5[k_eff - 1] = (iu, v);
            let mut j = k_eff - 1;
            while j > 0
                && (top5[j].1 > top5[j - 1].1
                    || (top5[j].1.to_bits() == top5[j - 1].1.to_bits()
                        && top5[j].0 < top5[j - 1].0))
            {
                top5.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    let top1_hit = q_top1 == top5[0].0;
    let top5_hit = top5[..k_eff].iter().any(|&(idx, _)| idx == q_top1);
    Ok((kl_clean, top1_hit, top5_hit))
}
