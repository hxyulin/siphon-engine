# Siphon Formal Verification Suite (Lean 4)

Self-contained, zero-`sorry`, zero-Mathlib Lean 4 formal proofs for Siphon's sampling, attention, Gated DeltaNet, prefix caching, and quantization primitives (shared with Laminar).

## Quick Start

```sh
cd proofs
lake build
lake env lean Audit.lean   # Prints exact axiom dependencies of all main theorems
```

Builds cleanly from scratch in ~2–3 seconds on Lean 4 `v4.20.0` using only Lean core (`Init`).

## Modules

| Module | Grounded Source | Key Verified Properties |
|---|---|---|
| `Proofs/Algebra.lean` | — | Minimal `CommRing`, `OrderedField`, and `finSum` foundations |
| `Proofs/Race.lean` | `race.cuh`, `sample.cu`, `race.rs`, `model.rs` | `mix64` exact bijectivity (`unmix64`), `draw_key`/`tokenHash` injectivity, salt domain separation, coupled Gumbel-Max race losslessness & reduction-order invariance, beta-relaxed rejection sampling (`β = 1` exactness, zero out-of-support mass, `TV ≤ (1 - β) * A ≤ 1 - β`) |
| `Proofs/SampleFilter.lean` | `sample.cu` | 3-limb `2^40` fixed-point histogram overflow-freedom (`2^18 * 0x3fff < 2^32`), Ada (`kCluster = 1`) vs Blackwell (`kCluster = 8`) bit-identical merge, top-k/top-p/min-p argmax survival, tie-preservation, and monotonicity |
| `Proofs/OnlineSoftmax.lean` | FlashAttention / QSA | Online softmax tile merge monoid (associativity, commutativity), shift invariance, exact split/partition equivalence to full-sequence softmax attention |
| `Proofs/GdnChunk.lean` | `qwen4.cu` (`gdn_chunk64_*`) | Exact equivalence of state-independent chunked WY/UT recurrence to sequential rank-1 GDN over any `CommRing`, multi-chunk scan equivalence, and TreeWY prefix-branching corollary |
| `Proofs/PrefixCache.lean` | `state_contract.rs`, `prefix_cache.rs`, `model.rs` | `StateRecoverability` bounded meet-semilattice (`Recoverability3` + `ClosedBlock` `lcm`), strict append-only KV preservation, `kv_live` KV-skip observational equivalence & future-step preservation |
| `Proofs/QuantPack.lean` | `arch.cuh`, `lower_cuda.rs`, `hint4_cuda_prelude.cuh` | `BitVec 8 ↔ (BitVec 4, BitVec 4)` bijection, OCP FP4 E2M1 sign symmetry/zeros/monotonicity, exact Ada `sm_89` `prmt.b32` → IEEE-754 F16x2 equivalence over all 256 bytes, INT4 sign-extension, HINT4XL paired codeword repack bijection, dual-scale dot-product linearity |
