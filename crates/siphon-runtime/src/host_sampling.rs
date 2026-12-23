//! Host-side token sampling (`argmax`, `top_k`, `top_p`, `min_p`, `temperature`) and
//! DFlash-2 candidate selector lattice walking, shared across CUDA and Metal runtimes.

use std::collections::HashMap;

use siphon::SamplingParams;

use crate::nvfp4_host::bf16_bits_to_f32;

/// Returns the index of the largest element in `xs`.
#[must_use]
pub fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Advances a SplitMix64 PRNG state and returns the next 64-bit output.
#[must_use]
pub const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Advances a SplitMix64 PRNG state and returns a uniform `f32` in `[0.0, 1.0)`.
#[must_use]
pub fn splitmix64_f32(state: &mut u64) -> f32 {
    let z = splitmix64(state);
    ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

/// Computes normalized sampling probabilities from FP32 `logits` applying `temperature`,
/// `top_k`, `min_p`, and `top_p` truncation.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "host top-k/top-p/min-p filtered softmax fallback"
)]
pub fn softmax_with_sampling(logits: &[f32], sampling: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-6);
    let n = logits.len();
    let mut probs = vec![0.0_f32; n];
    if n == 0 {
        return probs;
    }

    let top_k = if sampling.top_k > 0 && (sampling.top_k as usize) < n {
        sampling.top_k as usize
    } else {
        0
    };
    let use_top_p = sampling.top_p > 0.0 && sampling.top_p < 1.0;
    let use_min_p = sampling.min_p > 0.0 && sampling.min_p < 1.0;

    if top_k > 0 {
        let mut idx: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let kth = top_k - 1;
        idx.select_nth_unstable_by(kth, |a, b| b.1.total_cmp(&a.1));
        let top = &mut idx[..top_k];
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let max_v = top[0].1 * inv_t;
        let mut weights = Vec::with_capacity(top_k);
        let mut sum = 0.0_f32;
        for &(id, l) in top.iter() {
            let w = (l * inv_t - max_v).exp();
            weights.push((id, w));
            sum += w;
        }
        let inv_sum = 1.0_f32 / sum.max(1e-30);
        let p_max = weights[0].1 * inv_sum;
        let min_p_thresh = if use_min_p {
            p_max * sampling.min_p
        } else {
            0.0
        };
        let mut kept_sum = 0.0_f32;
        let mut cum = 0.0_f32;
        for (rank, &(id, w)) in weights.iter().enumerate() {
            let p = w * inv_sum;
            if rank > 0 && p < min_p_thresh {
                break;
            }
            probs[id as usize] = w;
            kept_sum += w;
            cum += p;
            if use_top_p && cum >= sampling.top_p {
                break;
            }
        }
        let norm = 1.0_f32 / kept_sum.max(1e-30);
        for &(id, _) in &weights {
            let p = &mut probs[id as usize];
            if *p > 0.0 {
                *p *= norm;
            }
        }
        return probs;
    }

    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let v = l * inv_t;
        if v > max_v {
            max_v = v;
        }
    }
    // Any scaled logit > 20.0 below `max_v` has exp(-20) < 2.1e-9 (< 1e-9 after normalization).
    let cutoff = max_v - 20.0_f32;
    let mut sum = 0.0_f32;
    let mut active: Vec<(u32, f32)> = Vec::with_capacity(128);
    for (i, &l) in logits.iter().enumerate() {
        let v = l * inv_t;
        if v > cutoff {
            let w = (v - max_v).exp();
            probs[i] = w;
            sum += w;
            if use_top_p || use_min_p {
                active.push((i as u32, w));
            }
        }
    }
    let inv_sum = 1.0_f32 / sum.max(1e-30);
    if use_top_p || use_min_p {
        for &mut (_, ref mut w) in &mut active {
            *w *= inv_sum;
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if !active.is_empty() {
            let min_p_thresh = if use_min_p {
                active[0].1 * sampling.min_p
            } else {
                0.0
            };
            for &(id, _) in &active {
                probs[id as usize] = 0.0;
            }
            let mut kept_sum = 0.0_f32;
            let mut cum = 0.0_f32;
            for (rank, &(id, p)) in active.iter().enumerate() {
                if rank > 0 && p < min_p_thresh {
                    break;
                }
                probs[id as usize] = p;
                kept_sum += p;
                cum += p;
                if use_top_p && cum >= sampling.top_p {
                    break;
                }
            }
            let norm = 1.0_f32 / kept_sum.max(1e-30);
            for &(id, _) in &active {
                let p = &mut probs[id as usize];
                if *p > 0.0 {
                    *p *= norm;
                }
            }
        }
    } else {
        for p in &mut probs {
            if *p > 0.0 {
                *p *= inv_sum;
            }
        }
    }
    probs
}

/// Samples a token from host FP32 logits (greedy when `temperature <= 0.0`, otherwise
/// `top_k` / `min_p` / `top_p` filtered softmax using a zero-dense-allocation cutoff scan).
#[must_use]
pub fn sample_logits_host(logits: &[f32], sampling: &SamplingParams, rng: &mut u64) -> u32 {
    if sampling.temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-6);
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l > max_l {
            max_l = l;
        }
    }
    // Collect only logits within 20.0/inv_t of max_l (exp(-20) < 2.1e-9); avoids 129K exp() & 512KB alloc.
    let cutoff_l = max_l - 20.0_f32 * sampling.temperature.max(1e-6);
    let mut cand: Vec<(u32, f32)> = Vec::with_capacity(128);
    for (i, &l) in logits.iter().enumerate() {
        if l > cutoff_l {
            cand.push((i as u32, l));
        }
    }
    if cand.is_empty() {
        return argmax_f32(logits);
    }
    let top_k = if sampling.top_k > 0 && (sampling.top_k as usize) < n {
        sampling.top_k as usize
    } else {
        0
    };
    let use_top_p = sampling.top_p > 0.0 && sampling.top_p < 1.0;
    let use_min_p = sampling.min_p > 0.0 && sampling.min_p < 1.0;
    if top_k > 0 && cand.len() > top_k {
        cand.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        cand.truncate(top_k);
    }
    if use_top_p || use_min_p || top_k > 0 {
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }
    let max_v = max_l * inv_t;
    let mut sum = 0.0_f32;
    for &mut (_, ref mut l) in &mut cand {
        let w = (*l * inv_t - max_v).exp();
        *l = w;
        sum += w;
    }
    let inv_sum = 1.0_f32 / sum.max(1e-30);
    let mut kept = cand.len();
    let mut kept_sum = sum;
    if use_top_p || use_min_p {
        let p_max = cand[0].1 * inv_sum;
        let min_p_thresh = if use_min_p {
            p_max * sampling.min_p
        } else {
            0.0
        };
        kept = 0;
        kept_sum = 0.0;
        let mut cum = 0.0_f32;
        for (rank, &(_, w)) in cand.iter().enumerate() {
            let p = w * inv_sum;
            if rank > 0 && p < min_p_thresh {
                break;
            }
            kept += 1;
            kept_sum += w;
            cum += p;
            if use_top_p && cum >= sampling.top_p {
                break;
            }
        }
        kept = kept.max(1);
    }
    let target = splitmix64_f32(rng) * kept_sum;
    let mut cdf = 0.0_f32;
    for &(id, w) in &cand[..kept] {
        cdf += w;
        if target < cdf {
            return id;
        }
    }
    cand[kept - 1].0
}

/// Selects one candidate index from a DFlash-2 selector score row (`len == top_k <= 16`)
/// and returns `(chosen_index, draft_distribution_q_row)`.
#[must_use]
pub fn select_lattice_row(
    row: &[f32],
    top_k: usize,
    temperature: f32,
    rng: &mut u64,
) -> (usize, [f32; 16]) {
    let mut q_row = [0.0_f32; 16];
    if temperature <= 0.0 {
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (c, &s) in row[..top_k].iter().enumerate() {
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        q_row[best_c] = 1.0;
        return (best_c, q_row);
    }
    let inv_t = 1.0_f32 / temperature;
    let mut m = f32::NEG_INFINITY;
    for &s in &row[..top_k] {
        m = m.max(s * inv_t);
    }
    let mut sum = 0.0_f32;
    for (c, &s) in row[..top_k].iter().enumerate() {
        let w = (s * inv_t - m).exp();
        q_row[c] = w;
        sum += w;
    }
    let inv_sum = 1.0_f32 / sum.max(1e-30);
    for p in &mut q_row[..top_k] {
        *p *= inv_sum;
    }
    let u = splitmix64_f32(rng);
    let mut cdf = 0.0_f32;
    let mut chosen = top_k - 1;
    for (c, &p) in q_row[..top_k].iter().enumerate() {
        cdf += p;
        if u < cdf {
            chosen = c;
            break;
        }
    }
    (chosen, q_row)
}

/// Computes exact DFlash-2 candidate selector bilinear scores on host and walks the
/// `n_slots`-step lattice, returning `(draft_tokens, per_slot_q_rows)`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "computes exact DFlash-2 candidate selector bilinear scores on host and walks the 15-slot lattice"
)]
pub fn walk_selector_lattice_host(
    anchor_tok: u32,
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    n_slots: usize,
    top_k: usize,
    rank: usize,
    temperature: f32,
    rng: &mut u64,
) -> (Vec<u32>, Vec<[f32; 16]>) {
    let mut toks = Vec::with_capacity(n_slots);
    let mut qs = Vec::with_capacity(n_slots);
    let mut pred_tok = anchor_tok;
    let mut ph = vec![0.0_f32; rank];
    let mut row_scores = [0.0_f32; 16];

    for e in 0..n_slots {
        let pred_row = &pred_cb[pred_tok as usize * rank..(pred_tok as usize + 1) * rank];
        let h_row = &h_proj[e * rank..(e + 1) * rank];
        for d in 0..rank {
            ph[d] = bf16_bits_to_f32(pred_row[d]) * bf16_bits_to_f32(h_row[d]);
        }

        for (c, score_slot) in row_scores[..top_k].iter_mut().enumerate() {
            let succ_tok = cand_ids[e * top_k + c] as usize;
            let succ_row = &succ_cb[succ_tok * rank..(succ_tok + 1) * rank];
            // Match `laminar_dflash_selector_score`'s 8-warp (32-lane) FP32 reduction order.
            let mut tot = 0.0_f32;
            let n_warps = rank / 32;
            for w in 0..n_warps {
                let base = w * 32;
                let mut lane_sum = 0.0_f32;
                for l in 0..32 {
                    lane_sum += ph[base + l] * bf16_bits_to_f32(succ_row[base + l]);
                }
                tot += lane_sum;
            }
            for d in (n_warps * 32)..rank {
                tot += ph[d] * bf16_bits_to_f32(succ_row[d]);
            }
            *score_slot = unary_logits[e * top_k + c] + tot;
        }

        let (chosen_c, q_row) = select_lattice_row(&row_scores, top_k, temperature, rng);
        let next_tok = cand_ids[e * top_k + chosen_c];
        toks.push(next_tok);
        qs.push(q_row);
        pred_tok = next_tok;
    }
    (toks, qs)
}

/// Walks a precomputed DFlash-2 `[n_slots, top_k, top_k]` transition lattice to emit `n_slots`
/// draft tokens and their realized top-K proposal distributions `q_rows[e][0..top_k]`.
#[must_use]
pub fn walk_selector_lattice(
    cand_ids: &[u32],
    scores: &[f32],
    n_slots: usize,
    top_k: usize,
    temperature: f32,
    rng: &mut u64,
) -> (Vec<u32>, Vec<[f32; 16]>) {
    let mut toks = Vec::with_capacity(n_slots);
    let mut qs = Vec::with_capacity(n_slots);
    let mut prev_idx = 0usize;

    for e in 0..n_slots {
        let p_row = if e == 0 { 0 } else { prev_idx };
        let base = (e * top_k + p_row) * top_k;
        let row = &scores[base..base + top_k];
        let (chosen_c, q_row) = select_lattice_row(row, top_k, temperature, rng);
        toks.push(cand_ids[e * top_k + chosen_c]);
        qs.push(q_row);
        prev_idx = chosen_c;
    }
    (toks, qs)
}

/// Samples a correction token from `norm(max(0, target_probs - q_row))` over the sparse top-K
/// proposal support `cand_ids`.
#[must_use]
pub fn sample_residual(
    target_probs: &[f32],
    cand_ids: &[u32],
    q_row: &[f32; 16],
    rng: &mut u64,
) -> u32 {
    let mut res = target_probs.to_vec();
    for (&cid, &q) in cand_ids.iter().zip(q_row.iter()) {
        if let Some(p) = res.get_mut(cid as usize) {
            *p = (*p - q).max(0.0);
        }
    }
    let sum: f32 = res.iter().sum();
    if sum <= 1e-12 {
        return argmax_f32(target_probs);
    }
    let target = splitmix64_f32(rng) * sum;
    let mut acc = 0.0_f32;
    for (i, &p) in res.iter().enumerate() {
        acc += p;
        if target < acc {
            return i as u32;
        }
    }
    (res.len() - 1) as u32
}

/// Host-side exact lossless DFlash-2 speculative rejection sampling over target `logits`
/// (`[(n_slots + 1) * vocab]`) and candidate IDs (`[n_slots * top_k]`).
/// Returns `(emitted_tokens, accepted_drafts)`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "host DFlash-2 coupled rejection sampling needs logits, candidates, drafts, proposals, dims, and RNG"
)]
pub fn verify_dflash_stochastic_host(
    target_logits: &[f32],
    cand_ids: &[u32],
    draft_toks: &[u32],
    draft_q_rows: &[[f32; 16]],
    vocab: usize,
    top_k: usize,
    sampling: &SamplingParams,
    rng: &mut u64,
) -> (Vec<u32>, usize) {
    let n_slots = draft_toks.len();
    let mut emitted = Vec::with_capacity(n_slots + 1);
    let mut accepted = 0usize;

    for (e, &cand) in draft_toks.iter().enumerate() {
        let row_logits = &target_logits[e * vocab..(e + 1) * vocab];
        let target_probs = softmax_with_sampling(row_logits, sampling);
        let cand_ids_e = &cand_ids[e * top_k..(e + 1) * top_k];
        let q_row = &draft_q_rows[e];
        let c_pos = cand_ids_e.iter().position(|&id| id == cand).unwrap_or(0);
        let p_cand = target_probs[cand as usize];
        let q_cand = q_row[c_pos];
        let u = splitmix64_f32(rng);
        if q_cand > 0.0 && u * q_cand <= p_cand {
            emitted.push(cand);
            accepted += 1;
        } else {
            let corr = sample_residual(&target_probs, cand_ids_e, q_row, rng);
            emitted.push(corr);
            break;
        }
    }
    if accepted == n_slots {
        let bonus_logits = &target_logits[n_slots * vocab..(n_slots + 1) * vocab];
        let bonus = sample_logits_host(bonus_logits, sampling, rng);
        emitted.push(bonus);
    }
    (emitted, accepted)
}

#[inline]
fn xorshift64star_f64(rng: &mut u64) -> f64 {
    let mut x = if *rng == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *rng
    };
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng = x;
    #[expect(clippy::cast_precision_loss, reason = "standard 53-bit uniform float")]
    let f = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    f
}

/// Builds the sparse filtered probability distribution `(token_id, prob)` after temperature,
/// `min_p`, and `top_p` nucleus truncation.
#[must_use]
pub fn filtered_probs_sparse(logits: &[f32], temp: f32, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let inv_t = 1.0f32 / temp.max(1e-6);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min_l = if min_p > 0.0 && min_p < 1.0 {
        max_l + min_p.ln() / inv_t
    } else {
        f32::NEG_INFINITY
    };

    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum_w = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v >= min_l {
            let w = ((v - max_l) * inv_t).exp();
            if w > 0.0 {
                #[expect(clippy::cast_possible_truncation, reason = "vocab index fits in u32")]
                cands.push((i as u32, w));
                sum_w += f64::from(w);
            }
        }
    }
    if cands.is_empty() || sum_w <= 0.0 {
        return vec![(argmax_f32(logits), 1.0)];
    }

    if top_p > 0.0 && top_p < 1.0 && cands.len() > 1 {
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let target = f64::from(top_p) * sum_w;
        let mut acc = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &cands {
            acc += f64::from(w);
            keep += 1;
            if acc >= target {
                break;
            }
        }
        cands.truncate(keep.max(1));
        sum_w = acc;
    }

    #[expect(clippy::cast_possible_truncation, reason = "normalized probability")]
    let inv_sum = (1.0 / sum_w) as f32;
    for (_, w) in &mut cands {
        *w *= inv_sum;
    }
    cands
}

/// Exact lossless speculative rejection sampling (Leviathan et al.):
/// returns `None` if `draft_tok` is accepted, or `Some(resampled)` drawn from `norm(max(0, p - q))`.
#[must_use]
pub fn verify_stochastic_draft(
    draft_tok: u32,
    target_logits: &[f32],
    draft_logits: &[f32],
    temp: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut u64,
) -> Option<u32> {
    let p_vec = filtered_probs_sparse(target_logits, temp, top_p, min_p);
    let q_vec = filtered_probs_sparse(draft_logits, temp, top_p, min_p);
    let p_d = p_vec
        .iter()
        .find_map(|&(i, p)| (i == draft_tok).then_some(p))
        .unwrap_or(0.0);
    let q_d = q_vec
        .iter()
        .find_map(|&(i, q)| (i == draft_tok).then_some(q))
        .unwrap_or(0.0);
    let accept_prob = if q_d <= 0.0 {
        if p_d > 0.0 { 1.0 } else { 0.0 }
    } else {
        f64::from((p_d / q_d).min(1.0))
    };
    if xorshift64star_f64(rng) < accept_prob {
        return None;
    }

    let q_map: HashMap<u32, f32> = q_vec.into_iter().collect();
    let mut residual = Vec::with_capacity(p_vec.len());
    let mut r_sum = 0.0f64;
    for &(id, p) in &p_vec {
        let q = q_map.get(&id).copied().unwrap_or(0.0);
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            residual.push((id, diff));
            r_sum += f64::from(diff);
        }
    }
    if r_sum <= 0.0 {
        return Some(sample_logits_sparse(target_logits, temp, top_p, min_p, rng));
    }
    let u = xorshift64star_f64(rng) * r_sum;
    let mut acc = 0.0f64;
    for &(id, w) in &residual {
        acc += f64::from(w);
        if acc >= u {
            return Some(id);
        }
    }
    Some(residual.last().map_or(0, |x| x.0))
}

/// Samples a token ID from F32 logits using greedy (`temp <= 0`) or sparse temperature + `min_p` +
/// `top_p` nucleus sampling.
#[must_use]
pub fn sample_logits_sparse(
    logits: &[f32],
    temp: f32,
    top_p: f32,
    min_p: f32,
    rng: &mut u64,
) -> u32 {
    if temp <= 0.0 {
        return argmax_f32(logits);
    }
    let cands = filtered_probs_sparse(logits, temp, top_p, min_p);
    let u = xorshift64star_f64(rng);
    let mut acc = 0.0f64;
    for &(id, p) in &cands {
        acc += f64::from(p);
        if acc >= u {
            return id;
        }
    }
    cands.last().map_or(0, |x| x.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_respects_top_k_top_p_min_p() {
        let logits = [10.0_f32, 9.0, 5.0, 0.0];
        let p_topk = softmax_with_sampling(
            &logits,
            &SamplingParams {
                temperature: 1.0,
                top_k: 2,
                top_p: 1.0,
                min_p: 0.0,
                seed: 1,
            },
        );
        assert!(p_topk[0] > 0.7 && p_topk[1] > 0.2);
        assert_eq!(p_topk[2], 0.0);
        assert_eq!(p_topk[3], 0.0);
        assert!((p_topk.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        let p_minp = softmax_with_sampling(
            &logits,
            &SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.5,
                seed: 1,
            },
        );
        // exp(9-10) = 0.368 < 0.5, so only token 0 survives.
        assert!((p_minp[0] - 1.0).abs() < 1e-6);
        assert_eq!(p_minp[1], 0.0);
    }

    #[test]
    fn sample_logits_greedy() {
        let mut rng = 7u64;
        let tok = sample_logits_host(
            &[-1.0, 3.5, 2.0],
            &SamplingParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 7,
            },
            &mut rng,
        );
        assert_eq!(tok, 1);
    }
}
