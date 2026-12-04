#!/usr/bin/env python3
"""Prepare deterministic tokenized evaluation corpora for Qwen4-35B-A3B.

Generates four JSON arrays of u32 token IDs (compatible with Siphon's
`qwen4 --tokens-file <path>`) using Qwen 4's exact tokenizer
(`<model_dir>/tokenizer-compat/tokenizer.json`):

1. `wikitext2.json` (~2,048 tokens): Clean English prose from WikiText-2 test.
2. `code.json` (~2,048 tokens): Deterministic 50/50 Rust + Python source code
   sampled from this repository (with clean stdlib/algorithm fallback).
3. `math_reasoning.json` (~2,048 tokens): Multi-step GSM8K/MATH-style reasoning
   traces formatted in Qwen 4's exact `<|im_start|>...<think>...</think>...`
   chat protocol (matching `crates/siphon-cli/src/serve/chat.rs`).
4. `long_ctx_4k.json` (~4,096 tokens): Non-overlapping long-form WikiText-2
   test prose exceeding Qwen 4's 2,048-token QSA sparse indexer budget so
   perplexity/KL also exercise the sparse QSA attention regime.

Also writes `manifest.json` describing token counts, SHA-256 digests, tokenizer
provenance, and corpus sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Qwen 4 architectural constants (from crates/siphon/src/qwen4.rs).
QWEN4_VOCAB_SIZE = 248_320
QWEN4_QSA_INDEXER_BUDGET = 2048

# Qwen 4 default special token IDs (used only in --dry-run synthetic mode).
DRY_RUN_SPECIAL_IDS = {
    "<|endoftext|>": 248_044,
    "<|im_start|>": 248_045,
    "<|im_end|>": 248_046,
    "<think>": 248_068,
    "</think>": 248_069,
}

HF_WIKITEXT2_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Salesforce%2Fwikitext&config=wikitext-2-raw-v1&split=test"
)
HF_WIKITEXT2_PARQUET_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
HF_GSM8K_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai%2Fgsm8k&config=main&split=test"
)

# Deterministic repo source files for `code.json` (stable, license-clean).
REPO_RUST_FILES = [
    "crates/siphon/src/qwen4.rs",
    "crates/siphon/src/checkpoint.rs",
    "crates/siphon/src/prefix_hash.rs",
    "crates/siphon/src/format.rs",
]
REPO_PYTHON_FILES = [
    "scripts/pdl_audit.py",
    "reference/exact_products.py",
    "reference/capture_eval.py",
]

# Built-in fallback code snippets (used if invoked outside the Siphon checkout).
FALLBACK_RUST_CODE = '''\
// File: src/quant_nvfp4.rs
//! Block-scaled NVFP4 (E2M1 + E4M3) reference quantization helpers.

/// Positive E2M1 FP4 representable magnitudes indexed by 3-bit code `0..=7`.
pub const E2M1_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Quantizes a single f32 scalar to a 4-bit E2M1 nibble (bit 3 = sign).
#[must_use]
pub fn quantize_e2m1_scalar(value: f32) -> u8 {
    let sign = u8::from(value.is_sign_negative()) << 3;
    let mag = value.abs();
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &level) in E2M1_TABLE.iter().enumerate() {
        let err = (mag - level).abs();
        if err < best_err {
            best_err = err;
            best_code = idx as u8;
        }
    }
    sign | best_code
}

/// Decodes a packed byte holding two E2M1 values (low nibble = even, high nibble = odd).
#[must_use]
pub fn dequantize_e2m1_pair(byte: u8) -> (f32, f32) {
    let decode = |nibble: u8| -> f32 {
        let mag = E2M1_TABLE[usize::from(nibble & 0x7)];
        if (nibble & 0x8) != 0 { -mag } else { mag }
    };
    (decode(byte & 0x0f), decode(byte >> 4))
}

/// Computes KL(p || q), reverse KL(q || p), and Jensen-Shannon divergence from log-probs.
#[derive(Debug, Clone, Copy, Default)]
pub struct DistributionDivergence {
    pub forward_kl: f64,
    pub reverse_kl: f64,
    pub jsd: f64,
}

pub fn compute_divergences(log_p: &[f32], log_q: &[f32]) -> DistributionDivergence {
    assert_eq!(log_p.len(), log_q.len(), "vocabulary length mismatch");
    let mut fwd = 0.0f64;
    let mut rev = 0.0f64;
    let mut jsd = 0.0f64;
    let ln2 = std::f64::consts::LN_2;
    for (&lp_f32, &lq_f32) in log_p.iter().zip(log_q.iter()) {
        let lp = f64::from(lp_f32);
        let lq = f64::from(lq_f32);
        let p = lp.exp();
        let q = lq.exp();
        let m = 0.5 * (p + q);
        if p > 0.0 {
            fwd += p * (lp - lq);
            if m > 0.0 {
                jsd += 0.5 * p * (lp - m.ln());
            }
        }
        if q > 0.0 {
            rev += q * (lq - lp);
            if m > 0.0 {
                jsd += 0.5 * q * (lq - m.ln());
            }
        }
    }
    let _ = ln2;
    DistributionDivergence {
        forward_kl: fwd.max(0.0),
        reverse_kl: rev.max(0.0),
        jsd: jsd.max(0.0),
    }
}

/// Rolling polynomial hash used for prefix-cache block deduplication.
pub struct PrefixHasher {
    state: u64,
    count: usize,
}

impl PrefixHasher {
    const PRIME: u64 = 0x9e37_79b9_7f4a_7c15;

    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed, count: 0 }
    }

    pub fn push(&mut self, token: u32) -> u64 {
        let mixed = u64::from(token).wrapping_mul(Self::PRIME).rotate_left(27);
        self.state = self.state.wrapping_mul(0x517c_c1b7_2722_0a95) ^ mixed;
        self.count += 1;
        self.state
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}
'''

FALLBACK_PYTHON_CODE = '''\
# File: algorithms/sparse_eval.py
"""Deterministic reference algorithms for coding-distribution evaluation."""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, Hashable, Iterable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class LRUCache(Generic[K, V]):
    """Fixed-capacity O(1) Least Recently Used cache."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._store: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: K, value: V) -> K | None:
        evicted: K | None = None
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return None
        if len(self._store) >= self._capacity:
            evicted, _ = self._store.popitem(last=False)
        self._store[key] = value
        return evicted


@dataclass(frozen=True)
class WeightedEdge:
    dst: int
    weight: float


def dijkstra_shortest_paths(
    num_nodes: int,
    adjacency: list[list[WeightedEdge]],
    source: int,
) -> tuple[list[float], list[int]]:
    """Compute single-source shortest path distances and predecessor pointers."""
    dist = [math.inf] * num_nodes
    prev = [-1] * num_nodes
    dist[source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, source)]

    while heap:
        cur_d, u = heapq.heappop(heap)
        if cur_d > dist[u]:
            continue
        for edge in adjacency[u]:
            cand = cur_d + edge.weight
            if cand < dist[edge.dst]:
                dist[edge.dst] = cand
                prev[edge.dst] = u
                heapq.heappush(heap, (cand, edge.dst))
    return dist, prev


class FenwickTree:
    """1-indexed Binary Indexed Tree supporting O(log n) prefix sums."""

    def __init__(self, size: int) -> None:
        self._n = size
        self._tree = [0.0] * (size + 1)

    def add(self, index: int, delta: float) -> None:
        i = index + 1
        while i <= self._n:
            self._tree[i] += delta
            i += i & -i

    def prefix_sum(self, index: int) -> float:
        total = 0.0
        i = index + 1
        while i > 0:
            total += self._tree[i]
            i -= i & -i
        return total

    def range_sum(self, left: int, right: int) -> float:
        if left > right:
            return 0.0
        base = self.prefix_sum(left - 1) if left > 0 else 0.0
        return self.prefix_sum(right) - base


def top_k_indices(scores: Iterable[float], k: int) -> list[int]:
    """Return indices of the top-k highest scores in descending order."""
    indexed = [(val, idx) for idx, val in enumerate(scores)]
    best = heapq.nlargest(k, indexed, key=lambda pair: (pair[0], -pair[1]))
    return [idx for _, idx in best]
'''

# Curated, mathematically verified GSM8K + MATH-style multi-step reasoning traces
# formatted cleanly for Qwen 4 (`<|im_start|>...<think>...</think>...<|im_end|>`).
MATH_REASONING_EXAMPLES: list[dict[str, str]] = [
    {
        "id": "gsm8k_bakery_batches",
        "question": (
            "A neighborhood bakery bakes 18 trays of croissants every morning, with 14 croissants "
            "per tray. Before noon, they sell 5/7 of the croissants at $4.25 each. In the "
            "afternoon, they reduce the price by 20% and sell 75% of the remaining croissants. "
            "The unsold croissants are donated to a shelter. How much total revenue, in dollars, "
            "does the bakery earn from croissants that day?"
        ),
        "reasoning": (
            "Let's break this down step by step.\n"
            "1. Total croissants baked: 18 trays * 14 croissants/tray = 252 croissants.\n"
            "2. Morning sales: (5/7) * 252 = 5 * 36 = 180 croissants.\n"
            "   Morning revenue: 180 * $4.25 = 180 * (4 + 0.25) = 720 + 45 = $765.00.\n"
            "3. Remaining croissants after morning: 252 - 180 = 72 croissants.\n"
            "   Double check: (2/7) * 252 = 2 * 36 = 72. Correct.\n"
            "4. Afternoon price: 20% discount off $4.25 means 0.80 * 4.25.\n"
            "   0.8 * 4 = 3.20, and 0.8 * 0.25 = 0.20, so afternoon price = $3.40.\n"
            "5. Afternoon quantity sold: 75% of 72 = (3/4) * 72 = 3 * 18 = 54 croissants.\n"
            "   Afternoon revenue: 54 * $3.40 = 54 * 3 + 54 * 0.4 = 162 + 21.60 = $183.60.\n"
            "6. Total revenue: $765.00 + $183.60 = $948.60.\n"
            "Let's verify: 18 croissants remain unsold (72 - 54 = 18), donated for $0. "
            "Revenue arithmetic: 765 + 183.6 = 948.6. Everything checks out."
        ),
        "answer": (
            "The bakery bakes $18 \\times 14 = 252$ croissants.\n\n"
            "- **Morning:** $\\frac{5}{7} \\times 252 = 180$ croissants sold at $\\$4.25$ each, "
            "earning $180 \\times 4.25 = \\$765.00$.\n"
            "- **Afternoon:** $252 - 180 = 72$ croissants remain; $75\\%$ of them ($54$ croissants) "
            "are sold at $0.80 \\times \\$4.25 = \\$3.40$ each, earning $54 \\times 3.40 = \\$183.60$.\n\n"
            "Total revenue is $\\$765.00 + \\$183.60 = \\boxed{\\$948.60}$."
        ),
    },
    {
        "id": "math_crt_remainder",
        "question": (
            "Find the smallest positive integer $n$ such that $n \\equiv 3 \\pmod{5}$, "
            "$n \\equiv 5 \\pmod{7}$, and $n \\equiv 7 \\pmod{11}$."
        ),
        "reasoning": (
            "We need to solve the system of congruences:\n"
            "  n ≡ 3 (mod 5)\n"
            "  n ≡ 5 (mod 7)\n"
            "  n ≡ 7 (mod 11)\n"
            "Notice first that the moduli 5, 7, and 11 are pairwise coprime, so by the Chinese "
            "Remainder Theorem there is a unique solution modulo 5 * 7 * 11 = 385.\n"
            "Also check if there is a neat pattern: 3 = 5 - 2, 5 = 7 - 2, while 7 = 11 - 4. "
            "So the first two congruences both say n ≡ -2 (mod 5) and n ≡ -2 (mod 7)!\n"
            "That immediately combines the first two into:\n"
            "  n ≡ -2 (mod 35), i.e. n = 35k - 2 for some integer k >= 1.\n"
            "Now substitute into the third congruence modulo 11:\n"
            "  35k - 2 ≡ 7 (mod 11)\n"
            "  35k ≡ 9 (mod 11)\n"
            "Since 35 = 3 * 11 + 2, we have 35 ≡ 2 (mod 11), so:\n"
            "  2k ≡ 9 (mod 11).\n"
            "Multiply both sides by 6 (since 6 * 2 = 12 ≡ 1 mod 11):\n"
            "  k ≡ 54 ≡ 10 (mod 11).\n"
            "The smallest positive k is k = 10.\n"
            "Then n = 35 * 10 - 2 = 348.\n"
            "Let's verify all three congruences:\n"
            "  348 = 5 * 69 + 3 -> remainder 3 (mod 5). Correct.\n"
            "  348 = 7 * 49 + 5 -> 7 * 49 = 343, 348 - 343 = 5 (mod 7). Correct.\n"
            "  348 = 11 * 31 + 7 -> 11 * 31 = 341, 348 - 341 = 7 (mod 11). Correct.\n"
            "Since 0 < 348 < 385, 348 is the smallest positive solution."
        ),
        "answer": (
            "The first two congruences are equivalent to $n \\equiv -2 \\pmod{5}$ and "
            "$n \\equiv -2 \\pmod{7}$, so $n = 35k - 2$. Substituting into the third congruence:\n"
            "$$35k - 2 \\equiv 7 \\pmod{11} \\implies 2k \\equiv 9 \\pmod{11} \\implies k \\equiv 10 \\pmod{11}.$$\n"
            "Taking $k = 10$ yields $n = 35(10) - 2 = \\boxed{348}$."
        ),
    },
    {
        "id": "math_vieta_cubes",
        "question": (
            "Let $r_1, r_2, r_3$ be the roots of the cubic polynomial $x^3 - 6x^2 + 11x - 5 = 0$. "
            "Compute $r_1^3 + r_2^3 + r_3^3$."
        ),
        "reasoning": (
            "By Vieta's formulas for x^3 - 6x^2 + 11x - 5 = 0:\n"
            "  e1 = r1 + r2 + r3 = 6\n"
            "  e2 = r1*r2 + r2*r3 + r3*r1 = 11\n"
            "  e3 = r1*r2*r3 = 5\n"
            "We want p3 = r1^3 + r2^3 + r3^3.\n"
            "Method 1 (Newton's identities):\n"
            "  p1 = e1 = 6\n"
            "  p2 = e1*p1 - 2*e2 = 6*6 - 2*11 = 36 - 22 = 14\n"
            "  p3 = e1*p2 - e2*p1 + 3*e3 = 6*14 - 11*6 + 3*5 = 84 - 66 + 15 = 33.\n"
            "Method 2 (Direct polynomial identity):\n"
            "Since each root satisfies r_i^3 = 6 r_i^2 - 11 r_i + 5, summing over i = 1, 2, 3:\n"
            "  p3 = 6*p2 - 11*p1 + 15.\n"
            "With p1 = 6 and p2 = (r1+r2+r3)^2 - 2*(r1r2+r2r3+r3r1) = 36 - 22 = 14:\n"
            "  p3 = 6*14 - 11*6 + 15 = 84 - 66 + 15 = 33.\n"
            "Method 3 (Standard algebraic identity):\n"
            "  r1^3 + r2^3 + r3^3 - 3*r1*r2*r3 = (r1+r2+r3)*((r1+r2+r3)^2 - 3*(r1r2+r2r3+r3r1))\n"
            "  = 6 * (36 - 33) = 6 * 3 = 18.\n"
            "  So p3 = 18 + 3*5 = 33.\n"
            "All three independent methods give 33."
        ),
        "answer": (
            "By Vieta's formulas, $e_1 = r_1 + r_2 + r_3 = 6$, $e_2 = r_1r_2 + r_2r_3 + r_3r_1 = 11$, "
            "and $e_3 = r_1r_2r_3 = 5$. Using $r_1^3 + r_2^3 + r_3^3 = e_1(e_1^2 - 3e_2) + 3e_3$:\n"
            "$$r_1^3 + r_2^3 + r_3^3 = 6(36 - 33) + 3(5) = 18 + 15 = \\boxed{33}.$$"
        ),
    },
    {
        "id": "math_combinatorics_committee",
        "question": (
            "A university department has 7 computer scientists and 5 mathematicians. How many "
            "5-person committees can be formed that include at least 2 computer scientists and "
            "at least 2 mathematicians, if two specific computer scientists, Alice and Bob, "
            "refuse to serve on the same committee?"
        ),
        "reasoning": (
            "A 5-person committee with at least 2 CS and at least 2 Math can have only two "
            "possible compositions:\n"
            "  Case A: 3 CS and 2 Math.\n"
            "  Case B: 2 CS and 3 Math.\n"
            "Let's count each case without the Alice-Bob restriction, then subtract committees "
            "containing BOTH Alice and Bob.\n"
            "Case A (3 CS, 2 Math):\n"
            "  - Total ways without restriction: C(7, 3) * C(5, 2) = 35 * 10 = 350.\n"
            "  - Invalid (both Alice and Bob included): choose 1 more CS from the remaining 5, "
            "and 2 Math from 5 -> C(5, 1) * C(5, 2) = 5 * 10 = 50.\n"
            "  - Valid for Case A: 350 - 50 = 300.\n"
            "Case B (2 CS, 3 Math):\n"
            "  - Total ways without restriction: C(7, 2) * C(5, 3) = 21 * 10 = 210.\n"
            "  - Invalid (both Alice and Bob included): the 2 CS slots are completely filled by "
            "Alice and Bob -> 1 * C(5, 3) = 10.\n"
            "  - Valid for Case B: 210 - 10 = 200.\n"
            "Total valid committees = 300 + 200 = 500.\n"
            "Let's double check by partitioning by Alice/Bob membership directly:\n"
            "  - Neither Alice nor Bob (pick from 5 other CS):\n"
            "    3 CS, 2 M: C(5, 3)*C(5, 2) = 10*10 = 100.\n"
            "    2 CS, 3 M: C(5, 2)*C(5, 3) = 10*10 = 100. Subtotal = 200.\n"
            "  - Exactly one of Alice or Bob (2 choices for which one):\n"
            "    3 CS, 2 M: 2 * C(5, 2) * C(5, 2) = 2 * 10 * 10 = 200.\n"
            "    2 CS, 3 M: 2 * C(5, 1) * C(5, 3) = 2 * 5 * 10 = 100. Subtotal = 300.\n"
            "Total = 200 + 300 = 500. Exact agreement!"
        ),
        "answer": (
            "The committee must consist of either $(3\\text{ CS}, 2\\text{ Math})$ or "
            "$(2\\text{ CS}, 3\\text{ Math})$:\n\n"
            "- **3 CS, 2 Math:** $\\binom{7}{3}\\binom{5}{2} - \\binom{5}{1}\\binom{5}{2} "
            "= 350 - 50 = 300$.\n"
            "- **2 CS, 3 Math:** $\\binom{7}{2}\\binom{5}{3} - \\binom{5}{0}\\binom{5}{3} "
            "= 210 - 10 = 200$.\n\n"
            "Summing both cases gives $300 + 200 = \\boxed{500}$ valid committees."
        ),
    },
    {
        "id": "math_probability_urns",
        "question": (
            "Urn A contains 4 red balls and 6 blue balls. Urn B contains 7 red balls and 3 blue "
            "balls. One ball is drawn uniformly at random from Urn A and transferred to Urn B "
            "without looking at its color. Then a ball is drawn uniformly at random from Urn B "
            "and turns out to be red. What is the probability that the ball transferred from "
            "Urn A was red?"
        ),
        "reasoning": (
            "Let R1 be the event that the transferred ball from Urn A is red, and B1 that it is "
            "blue. Let R2 be the event that the ball subsequently drawn from Urn B is red.\n"
            "Prior probabilities from Urn A (4 red, 6 blue, total 10):\n"
            "  P(R1) = 4/10 = 2/5\n"
            "  P(B1) = 6/10 = 3/5\n"
            "Conditional probabilities for Urn B (originally 7 red, 3 blue, becomes 11 balls):\n"
            "  If R1 occurs, Urn B has 8 red and 3 blue -> P(R2 | R1) = 8/11.\n"
            "  If B1 occurs, Urn B has 7 red and 4 blue -> P(R2 | B1) = 7/11.\n"
            "By the Law of Total Probability:\n"
            "  P(R2) = P(R1)*P(R2 | R1) + P(B1)*P(R2 | B1)\n"
            "        = (4/10)*(8/11) + (6/10)*(7/11)\n"
            "        = (32 + 42) / 110 = 74 / 110 = 37 / 55.\n"
            "By Bayes' Theorem:\n"
            "  P(R1 | R2) = [P(R1)*P(R2 | R1)] / P(R2) = (32/110) / (74/110) = 32 / 74 = 16 / 37.\n"
            "Check gcd(16, 37) = 1 since 37 is prime. Also 16/37 ≈ 0.4324 > 0.40, which makes "
            "intuitive sense because observing a red ball from Urn B gives mild evidence that "
            "a red ball was added."
        ),
        "answer": (
            "Using Bayes' theorem, let $R_1$ be transferring a red ball and $R_2$ be drawing a "
            "red ball from Urn B:\n"
            "$$P(R_1 \\mid R_2) = \\frac{\\frac{4}{10} \\cdot \\frac{8}{11}}"
            "{\\frac{4}{10} \\cdot \\frac{8}{11} + \\frac{6}{10} \\cdot \\frac{7}{11}} "
            "= \\frac{32}{32 + 42} = \\frac{32}{74} = \\boxed{\\frac{16}{37}}.$$"
        ),
    },
    {
        "id": "math_telescoping_series",
        "question": (
            "Evaluate the exact value of the finite sum "
            "$S = \\sum_{k=1}^{48} \\frac{1}{k(k+1)(k+2)}$ as a reduced fraction."
        ),
        "reasoning": (
            "We can telescope 1 / [k(k+1)(k+2)] by expressing it as a difference of consecutive "
            "2-factor reciprocals:\n"
            "  1 / [k(k+1)] - 1 / [(k+1)(k+2)] = [(k+2) - k] / [k(k+1)(k+2)] = 2 / [k(k+1)(k+2)].\n"
            "Therefore:\n"
            "  1 / [k(k+1)(k+2)] = (1/2) * (1/[k(k+1)] - 1/[(k+1)(k+2)]).\n"
            "Summing from k = 1 to N = 48:\n"
            "  S = (1/2) * [ 1/(1*2) - 1/(49*50) ]\n"
            "    = (1/2) * [ 1/2 - 1/2450 ]\n"
            "    = (1/2) * [ (1225 - 1) / 2450 ]\n"
            "    = (1/2) * [ 1224 / 2450 ]\n"
            "    = 612 / 2450.\n"
            "Reduce 612 / 2450:\n"
            "  Both are even -> 306 / 1225.\n"
            "  Factor 1225 = 25 * 49 = 5^2 * 7^2.\n"
            "  Check if 306 is divisible by 5: no (ends in 6).\n"
            "  Check if 306 is divisible by 7: 7 * 43 = 301, remainder 5 -> no.\n"
            "So 306 / 1225 is fully reduced.\n"
            "Quick sanity check with N = 1: (1/2)*(1/2 - 1/6) = (1/2)*(1/3) = 1/6 = 1/(1*2*3). "
            "With N = 2: 1/6 + 1/24 = 5/24, formula gives (1/2)*(1/2 - 1/12) = (1/2)*(5/12) = 5/24. "
            "Formula is verified!"
        ),
        "answer": (
            "Using the telescoping identity "
            "$\\frac{1}{k(k+1)(k+2)} = \\frac{1}{2}\\left(\\frac{1}{k(k+1)} - "
            "\\frac{1}{(k+1)(k+2)}\\right)$:\n"
            "$$S = \\frac{1}{2}\\left(\\frac{1}{1 \\cdot 2} - \\frac{1}{49 \\cdot 50}\\right) "
            "= \\frac{1}{2}\\left(\\frac{1224}{2450}\\right) = \\frac{612}{2450} "
            "= \\boxed{\\frac{306}{1225}}.$$"
        ),
    },
    {
        "id": "math_geometry_triangle_inradius",
        "question": (
            "A triangle has side lengths $13$, $14$, and $15$. Find the ratio of its circumradius "
            "$R$ to its inradius $r$, expressed as a reduced fraction."
        ),
        "reasoning": (
            "Let the side lengths be a = 13, b = 14, c = 15.\n"
            "1. Semi-perimeter s = (13 + 14 + 15) / 2 = 42 / 2 = 21.\n"
            "2. Area by Heron's formula:\n"
            "   K = sqrt(s * (s - a) * (s - b) * (s - c))\n"
            "     = sqrt(21 * 8 * 7 * 6)\n"
            "     = sqrt((3 * 7) * (8) * 7 * (2 * 3))\n"
            "     = sqrt(3^2 * 7^2 * 16) = 3 * 7 * 4 = 84.\n"
            "   (Check: dropping the altitude to side 14 splits it into 5 and 9, giving two right "
            "triangles 5-12-13 and 9-12-15! So height = 12, Area = (1/2)*14*12 = 84. Confirmed!)\n"
            "3. Inradius r = K / s = 84 / 21 = 4.\n"
            "4. Circumradius R = (a * b * c) / (4 * K) = (13 * 14 * 15) / (4 * 84).\n"
            "   Simplify: 14 / 84 = 1 / 6; 15 / 6 = 5 / 2.\n"
            "   So R = (13 * 5) / (4 * 2) = 65 / 8.\n"
            "5. Ratio R / r = (65 / 8) / 4 = 65 / 32.\n"
            "Check Euler's inequality: R >= 2r -> 65/8 = 8.125 >= 8. Holds cleanly, and "
            "gcd(65, 32) = 1 since 65 = 5*13 and 32 = 2^5."
        ),
        "answer": (
            "With semi-perimeter $s = 21$, Heron's formula gives area "
            "$K = \\sqrt{21 \\cdot 8 \\cdot 7 \\cdot 6} = 84$. Thus:\n"
            "- Inradius: $r = \\frac{K}{s} = \\frac{84}{21} = 4$.\n"
            "- Circumradius: $R = \\frac{13 \\cdot 14 \\cdot 15}{4 \\cdot 84} = \\frac{65}{8}$.\n\n"
            "Therefore $\\frac{R}{r} = \\frac{65/8}{4} = \\boxed{\\frac{65}{32}}$."
        ),
    },
    {
        "id": "gsm8k_pipes_tank",
        "question": (
            "Pipe A alone can fill a reservoir in 12 hours, and Pipe B alone can fill it in 18 "
            "hours. A drain Pipe C can empty the full reservoir in 36 hours. Starting from an "
            "empty reservoir, Pipes A and B run together for 4 hours, after which Pipe C is also "
            "opened while A and B stay open. How many total hours from the start does it take "
            "to fill the reservoir?"
        ),
        "reasoning": (
            "Let's express rates in fractions of the reservoir per hour (common denominator 36):\n"
            "  Rate(A) = +1/12 = +3/36 per hour\n"
            "  Rate(B) = +1/18 = +2/36 per hour\n"
            "  Rate(C) = -1/36 per hour\n"
            "Phase 1 (first 4 hours, A and B open):\n"
            "  Combined rate = (3 + 2)/36 = 5/36 per hour.\n"
            "  Fraction filled in 4 hours = 4 * (5/36) = 20/36 = 5/9.\n"
            "  Remaining fraction to fill = 1 - 20/36 = 16/36 = 4/9.\n"
            "Phase 2 (A, B, and C all open):\n"
            "  Combined net rate = (3 + 2 - 1)/36 = 4/36 = 1/9 per hour.\n"
            "  Time to fill remaining 4/9 at rate 1/9 per hour = (4/9) / (1/9) = 4 hours.\n"
            "Total time from the start = 4 + 4 = 8 hours.\n"
            "Verification: in 8 hours, A supplies 8/12 = 2/3, B supplies 8/18 = 4/9, and C drains "
            "for 4 hours removing 4/36 = 1/9. Net volume = 6/9 + 4/9 - 1/9 = 9/9 = 1 full tank!"
        ),
        "answer": (
            "During the first $4$ hours, Pipes A and B fill at rate "
            "$\\frac{1}{12} + \\frac{1}{18} = \\frac{5}{36}$ tank/hr, filling $\\frac{20}{36} = "
            "\\frac{5}{9}$ of the reservoir. With Pipe C opened, the net rate becomes "
            "$\\frac{5}{36} - \\frac{1}{36} = \\frac{1}{9}$ tank/hr, requiring another "
            "$\\frac{4/9}{1/9} = 4$ hours. Total time is $4 + 4 = \\boxed{8}$ hours."
        ),
    },
    {
        "id": "math_linear_recurrence",
        "question": (
            "A sequence $(a_n)_{n \\ge 0}$ satisfies $a_0 = 2$, $a_1 = 5$, and "
            "$a_n = 5a_{n-1} - 6a_{n-2}$ for all $n \\ge 2$. Compute $a_7$."
        ),
        "reasoning": (
            "The characteristic equation is r^2 - 5r + 6 = 0, which factors as (r - 2)(r - 3) = 0, "
            "so roots are r = 2 and r = 3.\n"
            "General form: a_n = A * 2^n + B * 3^n.\n"
            "Using initial conditions:\n"
            "  n = 0: A + B = 2\n"
            "  n = 1: 2A + 3B = 5\n"
            "Subtract 2*(first) from second: B = 5 - 4 = 1, so A = 1.\n"
            "Thus a_n = 2^n + 3^n.\n"
            "Compute a_7 = 2^7 + 3^7 = 128 + 2187 = 2315.\n"
            "Let's verify term-by-term from the recurrence:\n"
            "  a_0 = 2\n"
            "  a_1 = 5\n"
            "  a_2 = 5(5) - 6(2) = 25 - 12 = 13  (2^2 + 3^2 = 4 + 9 = 13)\n"
            "  a_3 = 5(13) - 6(5) = 65 - 30 = 35  (8 + 27 = 35)\n"
            "  a_4 = 5(35) - 6(13) = 175 - 78 = 97  (16 + 81 = 97)\n"
            "  a_5 = 5(97) - 6(35) = 485 - 210 = 275  (32 + 243 = 275)\n"
            "  a_6 = 5(275) - 6(97) = 1375 - 582 = 793  (64 + 729 = 793)\n"
            "  a_7 = 5(793) - 6(275) = 3965 - 1650 = 2315  (128 + 2187 = 2315).\n"
            "Exact match!"
        ),
        "answer": (
            "The characteristic polynomial $r^2 - 5r + 6 = (r - 2)(r - 3)$ yields the closed form "
            "$a_n = 2^n + 3^n$ matching $a_0 = 2$ and $a_1 = 5$. Hence "
            "$a_7 = 2^7 + 3^7 = 128 + 2187 = \\boxed{2315}$."
        ),
    },
    {
        "id": "math_eigenvalues_trace",
        "question": (
            "A $2 \\times 2$ real matrix $M$ has trace $7$ and determinant $10$. Compute the "
            "trace of $M^4 - 3M^2 + 2I$."
        ),
        "reasoning": (
            "The characteristic polynomial of M is λ^2 - tr(M)*λ + det(M) = λ^2 - 7λ + 10 = 0.\n"
            "Factoring: (λ - 2)(λ - 5) = 0, so the eigenvalues of M are λ1 = 2 and λ2 = 5.\n"
            "For any polynomial p(x), the eigenvalues of p(M) are p(λ1) and p(λ2), and its trace "
            "is p(λ1) + p(λ2).\n"
            "Here p(x) = x^4 - 3x^2 + 2:\n"
            "  p(2) = 16 - 12 + 2 = 6.\n"
            "  p(5) = 625 - 75 + 2 = 552.\n"
            "Sum: tr(p(M)) = 6 + 552 = 558.\n"
            "Double check via power sums using Cayley-Hamilton (M^2 = 7M - 10I):\n"
            "  tr(I) = 2\n"
            "  tr(M) = 7\n"
            "  tr(M^2) = 7*7 - 10*2 = 29  (4 + 25 = 29)\n"
            "  tr(M^3) = 7*29 - 10*7 = 203 - 70 = 133  (8 + 125 = 133)\n"
            "  tr(M^4) = 7*133 - 10*29 = 931 - 290 = 641  (16 + 625 = 641)\n"
            "  tr(M^4 - 3M^2 + 2I) = 641 - 3(29) + 2(2) = 641 - 87 + 4 = 558.\n"
            "Both methods match!"
        ),
        "answer": (
            "The eigenvalues of $M$ satisfy $\\lambda^2 - 7\\lambda + 10 = 0$, giving "
            "$\\lambda_1 = 2$ and $\\lambda_2 = 5$. Evaluating $p(x) = x^4 - 3x^2 + 2$ at each "
            "eigenvalue gives $p(2) = 6$ and $p(5) = 552$, so "
            "$\\operatorname{tr}(M^4 - 3M^2 + 2I) = 6 + 552 = \\boxed{558}$."
        ),
    },
]


class TokenizerBackend:
    """Unified wrapper over HuggingFace `tokenizers`, `transformers`, or dry-run synthetic."""

    def __init__(
        self,
        backend_name: str,
        tok_path: Path | None,
        impl: Any,
        special_ids: dict[str, int],
    ) -> None:
        self.backend_name = backend_name
        self.tok_path = tok_path
        self._impl = impl
        self.special_ids = special_ids

    @classmethod
    def load(
        cls,
        model_dir: Path | None,
        tokenizer_path: Path | None,
        dry_run: bool = False,
    ) -> TokenizerBackend:
        resolved = cls._resolve_path(model_dir, tokenizer_path)
        if resolved is None:
            if dry_run:
                return cls("dry_run_synthetic", None, None, dict(DRY_RUN_SPECIAL_IDS))
            raise FileNotFoundError(
                "Could not locate Qwen 4 tokenizer. Pass --model-dir <path> "
                "(containing tokenizer-compat/tokenizer.json or tokenizer.json) "
                "or --tokenizer <path/to/tokenizer.json>."
            )

        # Preferred backend: Rust HuggingFace `tokenizers` (matches Siphon's `tokenizers` crate).
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tok = Tokenizer.from_file(str(resolved))
            if hasattr(tok, "encode_special_tokens"):
                tok.encode_special_tokens = True
            specials = cls._extract_specials(
                lambda name: tok.token_to_id(name),
                strict=not dry_run,
            )
            return cls("tokenizers", resolved, tok, specials)
        except ImportError:
            pass

        # Secondary backend: `transformers` fast tokenizer.
        try:
            from transformers import PreTrainedTokenizerFast  # type: ignore[import-not-found]

            tok = PreTrainedTokenizerFast(tokenizer_file=str(resolved))
            specials = cls._extract_specials(
                lambda name: tok.convert_tokens_to_ids(name),
                strict=not dry_run,
            )
            return cls("transformers", resolved, tok, specials)
        except ImportError:
            pass

        if dry_run:
            return cls("dry_run_synthetic", resolved, None, dict(DRY_RUN_SPECIAL_IDS))

        raise RuntimeError(
            "Neither `tokenizers` nor `transformers` is installed in this Python environment.\n"
            "Install HuggingFace `tokenizers` (`pip install tokenizers` or `uv pip install tokenizers`) "
            "and re-run, or pass --dry-run to verify corpus assembly without tokenizing."
        )

    @staticmethod
    def _resolve_path(model_dir: Path | None, tokenizer_path: Path | None) -> Path | None:
        if tokenizer_path is not None:
            if tokenizer_path.is_file():
                return tokenizer_path
            raise FileNotFoundError(f"--tokenizer file not found: {tokenizer_path}")
        if model_dir is not None:
            # Prefer Qwen 4's `tokenizer-compat/tokenizer.json`, then top-level `tokenizer.json`.
            for rel in ("tokenizer-compat/tokenizer.json", "tokenizer.json"):
                cand = model_dir / rel
                if cand.is_file():
                    return cand
        return None

    @staticmethod
    def _extract_specials(lookup: Any, strict: bool) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, fallback_id in DRY_RUN_SPECIAL_IDS.items():
            tid = lookup(name)
            if isinstance(tid, int) and tid >= 0:
                out[name] = int(tid)
            elif strict and name in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
                raise ValueError(
                    f"Tokenizer is missing required Qwen 4 special token {name!r}. "
                    "Make sure you point to Qwen 4's tokenizer-compat/tokenizer.json."
                )
            else:
                out[name] = fallback_id
        return out

    def encode_plain(self, text: str) -> list[int]:
        """Encode plain text without adding BOS/EOS wrapper tokens."""
        if self.backend_name == "tokenizers":
            return [int(x) for x in self._impl.encode(text, add_special_tokens=False).ids]
        if self.backend_name == "transformers":
            return [int(x) for x in self._impl.encode(text, add_special_tokens=False)]
        # Synthetic deterministic BPE-like tokenizer (~4 chars per token) for --dry-run.
        pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+", text)
        ids: list[int] = []
        for piece in pieces:
            # Split long words into ~4-char subword chunks to approximate BPE token counts.
            step = 5 if piece.isalnum() and len(piece) > 6 else max(1, len(piece))
            for i in range(0, len(piece), step):
                chunk = piece[i : i + step]
                digest = hashlib.blake2b(chunk.encode("utf-8"), digest_size=4).digest()
                ids.append(int.from_bytes(digest, "little") % 240_000)
        return ids

    def special_id(self, name: str) -> int:
        return self.special_ids[name]

    def sha256(self) -> str | None:
        if self.tok_path is None or not self.tok_path.is_file():
            return None
        h = hashlib.sha256()
        with self.tok_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "siphon-qwen4-eval/1.0 (https://github.com/siphon-engine)",
            "Accept": "application/json,application/octet-stream,*/*",
        },
    )
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        req.add_header("Authorization", f"Bearer {hf_token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _normalize_wikitext(lines: list[str]) -> str:
    """Join WikiText-2 lines preserving natural article/paragraph breaks."""
    cleaned: list[str] = []
    blank_run = 0
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            blank_run += 1
            if blank_run <= 1 and cleaned:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip() + "\n"


def fetch_wikitext2_test(
    cache_dir: Path,
    wikitext_file: Path | None,
    min_chars: int,
    offline: bool,
    repo_root: Path,
) -> tuple[str, str]:
    """Fetch WikiText-2 raw test split via file -> cache -> datasets -> HF HTTP -> parquet."""
    if wikitext_file is not None:
        text = wikitext_file.read_text(encoding="utf-8")
        return text, f"local_file:{wikitext_file}"

    cache_path = cache_dir / "wikitext2_raw_test.txt"
    if cache_path.is_file():
        cached = cache_path.read_text(encoding="utf-8")
        if len(cached) >= min_chars:
            return cached, f"cached:Salesforce/wikitext:wikitext-2-raw-v1:test ({cache_path})"

    if not offline:
        # Tier 1: HuggingFace `datasets` if installed.
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            lines = [str(row["text"]) for row in ds]
            text = _normalize_wikitext(lines)
            if len(text) >= min_chars:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(text, encoding="utf-8")
                return text, "datasets:Salesforce/wikitext:wikitext-2-raw-v1:test"
        except Exception as exc:
            print(f"[wikitext2] `datasets` loader unavailable ({exc}); trying HF HTTP API...", file=sys.stderr)

        # Tier 2: Direct HuggingFace Datasets Server JSON API (pure stdlib HTTP).
        try:
            lines = []
            total_chars = 0
            offset = 0
            page_len = 100
            while total_chars < min_chars and offset < 5000:
                url = f"{HF_WIKITEXT2_ROWS_URL}&offset={offset}&length={page_len}"
                payload = json.loads(_http_get_bytes(url, timeout=30).decode("utf-8"))
                rows = payload.get("rows", [])
                if not rows:
                    break
                for entry in rows:
                    val = str(entry.get("row", {}).get("text", ""))
                    lines.append(val)
                    total_chars += len(val) + 1
                offset += len(rows)
            text = _normalize_wikitext(lines)
            if len(text) >= min_chars:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(text, encoding="utf-8")
                return text, f"hf_datasets_server:Salesforce/wikitext:wikitext-2-raw-v1:test (rows 0..{offset})"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as exc:
            print(f"[wikitext2] HF Datasets Server failed ({exc}); trying raw parquet...", file=sys.stderr)

        # Tier 3: Direct HuggingFace Parquet download + pyarrow/pandas.
        try:
            parquet_path = cache_dir / "wikitext2_test.parquet"
            cache_dir.mkdir(parents=True, exist_ok=True)
            if not parquet_path.is_file():
                parquet_path.write_bytes(_http_get_bytes(HF_WIKITEXT2_PARQUET_URL, timeout=60))
            try:
                import pyarrow.parquet as pq  # type: ignore[import-not-found]

                table = pq.read_table(parquet_path, columns=["text"])
                lines = [str(x) for x in table.column("text").to_pylist()]
            except ImportError:
                import pandas as pd  # type: ignore[import-not-found]

                df = pd.read_parquet(parquet_path, columns=["text"])
                lines = [str(x) for x in df["text"].tolist()]
            text = _normalize_wikitext(lines)
            if len(text) >= min_chars:
                cache_path.write_text(text, encoding="utf-8")
                return text, "hf_parquet:Salesforce/wikitext:wikitext-2-raw-v1:test"
        except Exception as exc:
            print(f"[wikitext2] HF parquet fallback failed ({exc}).", file=sys.stderr)

        raise RuntimeError(
            "Unable to download WikiText-2 test split from HuggingFace. "
            "Pass --wikitext-file <path> or --offline (for offline prose fallback)."
        )

    # Explicit --offline fallback: assemble deterministic long English prose from repo docs/prompts.
    parts: list[str] = []
    sources: list[str] = []
    candidates = [
        repo_root / "reference/prompts/anyhow.txt",
        repo_root / "reference/prompts/half.txt",
        repo_root / "reference/prompts/regex-readme.txt",
        repo_root / "README.md",
    ]
    for path in candidates:
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8"))
            sources.append(str(path.relative_to(repo_root)))
    if not parts:
        raise RuntimeError("No offline prose sources found in repository.")
    combined = "\n\n".join(parts)
    while len(combined) < min_chars:
        combined = combined + "\n\n" + "\n\n".join(parts)
    return combined, f"offline_fallback:{','.join(sources)}"


def build_code_corpus(
    tok: TokenizerBackend,
    repo_root: Path,
    target_tokens: int,
) -> tuple[list[int], str, dict[str, Any]]:
    """Build balanced 50/50 Rust + Python source code corpus."""
    rust_budget = target_tokens // 2
    py_budget = target_tokens - rust_budget

    rust_blocks: list[str] = []
    rust_sources: list[str] = []
    for rel in REPO_RUST_FILES:
        p = repo_root / rel
        if p.is_file():
            rust_blocks.append(f"// File: {rel}\n{p.read_text(encoding='utf-8')}\n")
            rust_sources.append(rel)
    if not rust_blocks:
        rust_blocks.append(FALLBACK_RUST_CODE)
        rust_sources.append("builtin:quant_nvfp4.rs")

    py_blocks: list[str] = []
    py_sources: list[str] = []
    for rel in REPO_PYTHON_FILES:
        p = repo_root / rel
        if p.is_file():
            py_blocks.append(f"# File: {rel}\n{p.read_text(encoding='utf-8')}\n")
            py_sources.append(rel)
    if not py_blocks:
        py_blocks.append(FALLBACK_PYTHON_CODE)
        py_sources.append("builtin:sparse_eval.py")

    rust_text = "\n".join(rust_blocks)
    py_text = "\n".join(py_blocks)

    rust_ids = tok.encode_plain(rust_text)
    py_ids = tok.encode_plain(py_text)

    if len(rust_ids) < rust_budget:
        rust_ids = (rust_ids * ((rust_budget // max(1, len(rust_ids))) + 1))[:rust_budget]
    else:
        rust_ids = rust_ids[:rust_budget]

    if len(py_ids) < py_budget:
        py_ids = (py_ids * ((py_budget // max(1, len(py_ids))) + 1))[:py_budget]
    else:
        py_ids = py_ids[:py_budget]

    ids = rust_ids + py_ids
    preview_text = (
        f"=== RUST ({len(rust_ids)} tokens from {rust_sources}) ===\n"
        f"{rust_text[:4000]}\n\n"
        f"=== PYTHON ({len(py_ids)} tokens from {py_sources}) ===\n"
        f"{py_text[:4000]}\n"
    )
    meta = {
        "source": "repo_rust_python_50_50",
        "rust_tokens": len(rust_ids),
        "python_tokens": len(py_ids),
        "rust_files": rust_sources,
        "python_files": py_sources,
    }
    return ids, preview_text, meta


def _fetch_gsm8k_examples(max_examples: int = 12) -> list[dict[str, str]]:
    """Optional fetch of GSM8K test problems via HF Datasets Server."""
    url = f"{HF_GSM8K_ROWS_URL}&offset=0&length={max_examples}"
    payload = json.loads(_http_get_bytes(url, timeout=30).decode("utf-8"))
    out: list[dict[str, str]] = []
    for idx, entry in enumerate(payload.get("rows", [])):
        row = entry.get("row", {})
        q = str(row.get("question", "")).strip()
        raw_a = str(row.get("answer", "")).strip()
        if not q or not raw_a:
            continue
        if "####" in raw_a:
            steps, final = raw_a.split("####", 1)
            # Strip GSM8K calculator annotations `<<...>>` for natural prose reasoning.
            steps_clean = re.sub(r"<<[^<>]*>>", "", steps).strip()
            final_clean = final.strip()
        else:
            steps_clean, final_clean = raw_a, raw_a
        out.append(
            {
                "id": f"gsm8k_test_{idx}",
                "question": q,
                "reasoning": steps_clean,
                "answer": f"Therefore, the final answer is $\\boxed{{{final_clean}}}$.",
            }
        )
    return out


def build_math_reasoning_corpus(
    tok: TokenizerBackend,
    target_tokens: int,
    use_gsm8k_hf: bool,
    offline: bool,
) -> tuple[list[int], str, dict[str, Any]]:
    """Build Qwen 4 formatted multi-step math reasoning corpus.

    Follows Siphon's exact `render_qwen4` layout (`crates/siphon-cli/src/serve/chat.rs`):
      <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n
      <|im_start|>user\n{question}<|im_end|>\n
      <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}<|im_end|>\n
    with special tokens stitched via exact `token_to_id` lookup.
    """
    examples = list(MATH_REASONING_EXAMPLES)
    source = "curated_qwen4_gsm8k_math_high_effort"

    if use_gsm8k_hf and not offline:
        try:
            extra = _fetch_gsm8k_examples(max_examples=12)
            if extra:
                examples = extra + examples
                source = "hf_gsm8k_test+curated_qwen4_math_high_effort"
        except Exception as exc:
            print(f"[math_reasoning] GSM8K HF fetch failed ({exc}); using curated suite.", file=sys.stderr)

    im_start = tok.special_id("<|im_start|>")
    im_end = tok.special_id("<|im_end|>")
    think_start = tok.special_id("<think>")
    think_end = tok.special_id("</think>")

    ids: list[int] = []
    text_parts: list[str] = []

    # Leading Qwen 4 system turn (exact format from chat.rs:770-794).
    ids.append(im_start)
    ids.extend(tok.encode_plain("system\nReasoning effort is set to high."))
    ids.append(im_end)
    ids.extend(tok.encode_plain("\n"))
    text_parts.append("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")

    used_ids: list[str] = []
    for ex in examples:
        if len(ids) >= target_tokens:
            break
        used_ids.append(ex["id"])

        ids.append(im_start)
        ids.extend(tok.encode_plain(f"user\n{ex['question']}"))
        ids.append(im_end)
        ids.extend(tok.encode_plain("\n"))

        ids.append(im_start)
        ids.extend(tok.encode_plain("assistant\n"))
        ids.append(think_start)
        ids.extend(tok.encode_plain(f"\n{ex['reasoning']}\n"))
        ids.append(think_end)
        ids.extend(tok.encode_plain(f"\n\n{ex['answer']}"))
        ids.append(im_end)
        ids.extend(tok.encode_plain("\n"))

        text_parts.append(
            f"<|im_start|>user\n{ex['question']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n{ex['reasoning']}\n</think>\n\n"
            f"{ex['answer']}<|im_end|>\n"
        )

    if len(ids) < target_tokens:
        raise RuntimeError(
            f"Math reasoning corpus produced only {len(ids)} tokens (< target {target_tokens})."
        )

    ids = ids[:target_tokens]
    meta = {
        "source": source,
        "reasoning_effort": "high",
        "examples_included": used_ids,
        "special_token_ids": {
            "<|im_start|>": im_start,
            "<|im_end|>": im_end,
            "<think>": think_start,
            "</think>": think_end,
        },
    }
    return ids, "".join(text_parts), meta


def split_wikitext_short_and_long(
    tok: TokenizerBackend,
    raw_text: str,
    short_tokens: int,
    long_tokens: int,
) -> tuple[list[int], list[int], str, str, dict[str, Any]]:
    """Tokenize WikiText-2 test into non-overlapping short (2K) and long (4K) slices."""
    all_ids = tok.encode_plain(raw_text)
    needed = short_tokens + long_tokens
    if len(all_ids) < needed:
        raise RuntimeError(
            f"WikiText-2 text tokenized to only {len(all_ids)} tokens; need at least {needed}."
        )

    short_ids = all_ids[:short_tokens]

    # Prefer starting `long_ctx_4k` on a clean WikiText article header (` = ... = `) after the
    # short slice so both slices begin cleanly and never overlap.
    long_start_char = 0
    approx_char_pos = int(len(raw_text) * (short_tokens / max(1, len(all_ids)))) + 512
    match = re.search(r"\n = [^=\n]+ = \n", raw_text[approx_char_pos:])
    if match is not None:
        cand_char = approx_char_pos + match.start() + 1
        cand_ids = tok.encode_plain(raw_text[cand_char:])
        if len(cand_ids) >= long_tokens:
            long_start_char = cand_char
            long_ids = cand_ids[:long_tokens]
            long_text = raw_text[cand_char : cand_char + 32_000]
        else:
            long_ids = all_ids[short_tokens : short_tokens + long_tokens]
            long_text = raw_text[approx_char_pos : approx_char_pos + 32_000]
    else:
        long_ids = all_ids[short_tokens : short_tokens + long_tokens]
        long_text = raw_text[approx_char_pos : approx_char_pos + 32_000]

    short_text = raw_text[: min(len(raw_text), 16_000)]
    split_info = {
        "short_token_span": [0, len(short_ids)],
        "long_start_char_offset": long_start_char,
        "non_overlapping": True,
        "qsa_indexer_budget": QWEN4_QSA_INDEXER_BUDGET,
        "long_sparse_tokens": max(0, len(long_ids) - QWEN4_QSA_INDEXER_BUDGET),
    }
    return short_ids, long_ids, short_text, long_text, split_info


def _sha256_tokens(ids: list[int]) -> str:
    h = hashlib.sha256()
    for tid in ids:
        h.update(int(tid).to_bytes(4, "little", signed=False))
    return h.hexdigest()


def _validate_tokens(name: str, ids: list[int]) -> None:
    if not ids:
        raise ValueError(f"Corpus {name!r} is empty")
    for idx, tid in enumerate(ids):
        if not isinstance(tid, int) or tid < 0 or tid >= QWEN4_VOCAB_SIZE:
            raise ValueError(
                f"Corpus {name!r} token[{idx}]={tid!r} out of Qwen 4 vocab range [0, {QWEN4_VOCAB_SIZE})"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare 4 deterministic tokenized evaluation corpora for Qwen4-35B-A3B."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to Qwen 4 checkpoint dir (uses tokenizer-compat/tokenizer.json).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Explicit path to Qwen 4 tokenizer.json (overrides --model-dir).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("qwen4_eval_corpora"),
        help="Output directory for *.json token arrays and manifest.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory for downloaded datasets (default: <out-dir>/.cache).",
    )
    parser.add_argument(
        "--wikitext-file",
        type=Path,
        default=None,
        help="Optional local plain-text WikiText-2 test file (skips network fetch).",
    )
    parser.add_argument("--wikitext-tokens", type=int, default=2048, help="Target tokens for wikitext2.json.")
    parser.add_argument("--code-tokens", type=int, default=2048, help="Target tokens for code.json.")
    parser.add_argument("--math-tokens", type=int, default=2048, help="Target tokens for math_reasoning.json.")
    parser.add_argument(
        "--long-ctx-tokens",
        type=int,
        default=4096,
        help="Target tokens for long_ctx_4k.json (must exceed 2048 for sparse QSA).",
    )
    parser.add_argument(
        "--gsm8k-hf",
        action="store_true",
        help="Prepend GSM8K test problems fetched from HuggingFace Datasets Server.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not make any network calls (uses repo prose fallback for WikiText-2).",
    )
    parser.add_argument(
        "--save-text",
        action="store_true",
        help="Also write human-readable *.preview.txt snapshots alongside token JSONs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate assembly using synthetic tokenizer if needed; print stats without writing real outputs unless --write-dry-run is set.",
    )
    parser.add_argument(
        "--write-dry-run",
        action="store_true",
        help="When combined with --dry-run, still write JSON outputs to --out-dir.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    out_dir: Path = args.out_dir
    cache_dir: Path = args.cache_dir or (out_dir / ".cache")

    if args.long_ctx_tokens <= QWEN4_QSA_INDEXER_BUDGET:
        print(
            f"[warn] --long-ctx-tokens={args.long_ctx_tokens} does not exceed Qwen 4's "
            f"QSA sparse indexer budget ({QWEN4_QSA_INDEXER_BUDGET}).",
            file=sys.stderr,
        )

    tok = TokenizerBackend.load(args.model_dir, args.tokenizer, dry_run=args.dry_run)
    print(
        f"[prepare_corpora] tokenizer backend={tok.backend_name} "
        f"path={tok.tok_path or '<synthetic>'}"
    )

    # Estimate required raw characters (~5 chars/token + generous margin for article alignment).
    min_wiki_chars = (args.wikitext_tokens + args.long_ctx_tokens + 1024) * 5
    wiki_raw, wiki_source = fetch_wikitext2_test(
        cache_dir=cache_dir,
        wikitext_file=args.wikitext_file,
        min_chars=min_wiki_chars,
        offline=args.offline or args.dry_run,
        repo_root=repo_root,
    )

    wiki_short_ids, long_ctx_ids, wiki_short_txt, long_ctx_txt, wiki_split = (
        split_wikitext_short_and_long(
            tok,
            wiki_raw,
            short_tokens=args.wikitext_tokens,
            long_tokens=args.long_ctx_tokens,
        )
    )
    code_ids, code_txt, code_meta = build_code_corpus(tok, repo_root, args.code_tokens)
    math_ids, math_txt, math_meta = build_math_reasoning_corpus(
        tok,
        target_tokens=args.math_tokens,
        use_gsm8k_hf=args.gsm8k_hf,
        offline=args.offline or args.dry_run,
    )

    corpora: list[tuple[str, list[int], str, dict[str, Any]]] = [
        (
            "wikitext2",
            wiki_short_ids,
            wiki_short_txt,
            {
                "description": "Clean English encyclopedic prose (WikiText-2 test split)",
                "source": wiki_source,
                "exceeds_qsa_budget": len(wiki_short_ids) > QWEN4_QSA_INDEXER_BUDGET,
                "span": wiki_split["short_token_span"],
            },
        ),
        (
            "code",
            code_ids,
            code_txt,
            {
                "description": "Balanced 50/50 Rust + Python source code distribution",
                "exceeds_qsa_budget": len(code_ids) > QWEN4_QSA_INDEXER_BUDGET,
                **code_meta,
            },
        ),
        (
            "math_reasoning",
            math_ids,
            math_txt,
            {
                "description": "Qwen 4 high-effort <think> multi-step GSM8K/MATH reasoning traces",
                "exceeds_qsa_budget": len(math_ids) > QWEN4_QSA_INDEXER_BUDGET,
                **math_meta,
            },
        ),
        (
            "long_ctx_4k",
            long_ctx_ids,
            long_ctx_txt,
            {
                "description": (
                    "Long-context WikiText-2 test prose exercising Qwen 4's sparse QSA attention "
                    f"(positions >= {QWEN4_QSA_INDEXER_BUDGET})"
                ),
                "source": wiki_source,
                "exceeds_qsa_budget": len(long_ctx_ids) > QWEN4_QSA_INDEXER_BUDGET,
                "qsa_indexer_budget": QWEN4_QSA_INDEXER_BUDGET,
                "sparse_tokens": max(0, len(long_ctx_ids) - QWEN4_QSA_INDEXER_BUDGET),
                "non_overlapping_with_wikitext2": wiki_split["non_overlapping"],
                "start_char_offset": wiki_split["long_start_char_offset"],
            },
        ),
    ]

    manifest_corpora: dict[str, Any] = {}
    for name, ids, _preview, meta in corpora:
        _validate_tokens(name, ids)
        manifest_corpora[name] = {
            "file": f"{name}.json",
            "num_tokens": len(ids),
            "sha256_u32le": _sha256_tokens(ids),
            "first_8_tokens": ids[:8],
            "last_8_tokens": ids[-8:],
            **meta,
        }

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "tokenizer": {
            "backend": tok.backend_name,
            "path": str(tok.tok_path) if tok.tok_path is not None else None,
            "sha256": tok.sha256(),
            "vocab_size": QWEN4_VOCAB_SIZE,
            "special_token_ids": tok.special_ids,
        },
        "corpora": manifest_corpora,
    }

    if args.dry_run and not args.write_dry_run:
        print("[dry-run] Validated all 4 corpora (no files written; pass --write-dry-run to write):")
        for name, entry in manifest_corpora.items():
            print(
                f"  - {name:16s}: {entry['num_tokens']:5d} tokens | "
                f"sparse_qsa={entry['exceeds_qsa_budget']!s:5s} | "
                f"sha256={entry['sha256_u32le'][:12]} | source={entry['source']}"
            )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids, preview, _meta in corpora:
        tok_file = out_dir / f"{name}.json"
        tok_file.write_text(json.dumps(ids) + "\n", encoding="utf-8")
        if args.save_text:
            (out_dir / f"{name}.preview.txt").write_text(preview, encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[prepare_corpora] Wrote 4 corpora + manifest to {out_dir}:")
    for name, entry in manifest_corpora.items():
        print(
            f"  - {name:16s}: {entry['num_tokens']:5d} tokens -> {out_dir / entry['file']} "
            f"(sha256={entry['sha256_u32le'][:12]})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
