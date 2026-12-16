/-
  Proofs/Race.lean
  Formal verification of Siphon's Exponential-Race (Gumbel-Max) sampler,
  SplitMix64 hash bijectivity, domain separation, coupled speculative sampling
  losslessness, and beta-relaxed / maximal-coupling rejection sampling.

  Grounded in:
    - crates/siphon-cuda/src/ops/include/race.cuh
    - crates/siphon-cuda/src/ops/sample/sample.cu
    - crates/siphon/src/race.rs
    - crates/siphon-cuda/src/model.rs
-/

import Proofs.Algebra

namespace Siphon.Race

open Siphon.Algebra
open Siphon.Algebra.CommRing
open Siphon.Algebra.OrderedField

/-! ## 1. SplitMix64 (`mix64`) Exact Bijectivity -/

/-- Exact SplitMix64 multiplier constants from `race.cuh:19-20` and `race.rs:21-22`. -/
def kMul1 : BitVec 64 := 0xbf58476d1ce4e5b9#64
def kMul2 : BitVec 64 := 0x94d049bb133111eb#64

/-- Exact multiplicative inverses modulo `2^64`. -/
def kMul1Inv : BitVec 64 := 0x96de1b173f119089#64
def kMul2Inv : BitVec 64 := 0x319642b2d24d8ec3#64

/-- Position salt (`race.cuh:28`, `race.rs:29`) and golden-ratio token stride (`race.cuh:42`). -/
def kPosSalt : BitVec 64 := 0x632be59bd9b4e019#64
def kTokenStride : BitVec 64 := 0x9e3779b97f4a7c15#64
def kTokenStrideInv : BitVec 64 := 0xf1de83e19937733d#64

/-- Domain-separation salts for beta-relaxed rejection sampling (`race.cuh:55-57`). -/
def kAcceptSalt : BitVec 64 := 0x517cc1b727220a95#64
def kAccept2Salt : BitVec 64 := 0x2545f4914f6cdd1d#64
def kResidSalt : BitVec 64 := 0x94d049bb133111eb#64

theorem kMul1_mul_inv : kMul1 * kMul1Inv = 1#64 := by decide
theorem kMul1Inv_mul : kMul1Inv * kMul1 = 1#64 := by decide
theorem kMul2_mul_inv : kMul2 * kMul2Inv = 1#64 := by decide
theorem kMul2Inv_mul : kMul2Inv * kMul2 = 1#64 := by decide
theorem kTokenStride_mul_inv : kTokenStride * kTokenStrideInv = 1#64 := by decide
theorem kTokenStrideInv_mul : kTokenStrideInv * kTokenStride = 1#64 := by decide

/-- Right xorshift `z ↦ z ⊕ (z >>> k)`. -/
def xorshiftR (k : Nat) (z : BitVec 64) : BitVec 64 :=
  z ^^^ (z >>> k)

/-- Exact inverse of `xorshiftR k` for any `k ≥ 16` (since `4 * k ≥ 64`). -/
def unxorshiftR (k : Nat) (z : BitVec 64) : BitVec 64 :=
  let y := z ^^^ (z >>> k)
  y ^^^ (y >>> (2 * k))

private theorem getLsbD_ushiftRight_eq (z : BitVec 64) (s i : Nat) :
    (z >>> s).getLsbD i = z.getLsbD (s + i) := by
  by_cases h : i < 64
  · simp [BitVec.getLsbD_ushiftRight, Nat.add_comm]
  · have h1 : 64 ≤ i := by omega
    have h2 : 64 ≤ s + i := by omega
    rw [BitVec.getLsbD_of_ge _ _ h1, BitVec.getLsbD_of_ge _ _ h2]

theorem unxorshiftR_xorshiftR {k : Nat} (hk : 16 ≤ k) (z : BitVec 64) :
    unxorshiftR k (xorshiftR k z) = z := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold unxorshiftR xorshiftR
  simp only [BitVec.getLsbD_xor, getLsbD_ushiftRight_eq]
  have hge : 64 ≤ k + (2 * k + (k + i)) := by omega
  have hfalse : z.getLsbD (k + (2 * k + (k + i))) = false :=
    BitVec.getLsbD_of_ge z _ hge
  have h2 : k + (k + i) = 2 * k + i := by omega
  have h3 : k + (2 * k + i) = 2 * k + (k + i) := by omega
  rw [h2, h3, hfalse]
  cases z.getLsbD i <;> cases z.getLsbD (k + i) <;>
    cases z.getLsbD (2 * k + i) <;> cases z.getLsbD (2 * k + (k + i)) <;> rfl

theorem xorshiftR_unxorshiftR {k : Nat} (hk : 16 ≤ k) (z : BitVec 64) :
    xorshiftR k (unxorshiftR k z) = z := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold unxorshiftR xorshiftR
  simp only [BitVec.getLsbD_xor, getLsbD_ushiftRight_eq]
  have hge : 64 ≤ k + (k + (2 * k + i)) := by omega
  have hfalse : z.getLsbD (k + (k + (2 * k + i))) = false :=
    BitVec.getLsbD_of_ge z _ hge
  have h2 : k + (k + i) = 2 * k + i := by omega
  have h3 : 2 * k + (k + i) = k + (2 * k + i) := by omega
  rw [h2, h3, hfalse]
  cases z.getLsbD i <;> cases z.getLsbD (k + i) <;>
    cases z.getLsbD (2 * k + i) <;> cases z.getLsbD (k + (2 * k + i)) <;> rfl

/-- Exact SplitMix64 finalizer matching `race.cuh:18-22` and `race.rs:20-24`. -/
def mix64 (z : BitVec 64) : BitVec 64 :=
  let z1 := xorshiftR 30 z * kMul1
  let z2 := xorshiftR 27 z1 * kMul2
  xorshiftR 31 z2

/-- Exact algebraic inverse of `mix64`. -/
def unmix64 (z : BitVec 64) : BitVec 64 :=
  let z2 := unxorshiftR 31 z
  let z1 := unxorshiftR 27 (z2 * kMul2Inv)
  unxorshiftR 30 (z1 * kMul1Inv)

theorem unmix64_mix64 (z : BitVec 64) : unmix64 (mix64 z) = z := by
  unfold unmix64 mix64
  dsimp only
  rw [unxorshiftR_xorshiftR (by decide : 16 ≤ 31)]
  rw [BitVec.mul_assoc, kMul2_mul_inv, BitVec.mul_one]
  rw [unxorshiftR_xorshiftR (by decide : 16 ≤ 27)]
  rw [BitVec.mul_assoc, kMul1_mul_inv, BitVec.mul_one]
  rw [unxorshiftR_xorshiftR (by decide : 16 ≤ 30)]

theorem mix64_unmix64 (z : BitVec 64) : mix64 (unmix64 z) = z := by
  unfold mix64 unmix64
  dsimp only
  rw [xorshiftR_unxorshiftR (by decide : 16 ≤ 30)]
  rw [BitVec.mul_assoc, kMul1Inv_mul, BitVec.mul_one]
  rw [xorshiftR_unxorshiftR (by decide : 16 ≤ 27)]
  rw [BitVec.mul_assoc, kMul2Inv_mul, BitVec.mul_one]
  rw [xorshiftR_unxorshiftR (by decide : 16 ≤ 31)]

theorem mix64_injective {a b : BitVec 64} (h : mix64 a = mix64 b) : a = b := by
  have h' := congrArg unmix64 h
  rw [unmix64_mix64, unmix64_mix64] at h'
  exact h'

theorem mix64_surjective (y : BitVec 64) : ∃ x : BitVec 64, mix64 x = y :=
  ⟨unmix64 y, mix64_unmix64 y⟩

/-- SplitMix64 bijectivity (`Function.Bijective mix64`). -/
theorem mix64_bijective :
    (∀ a b, mix64 a = mix64 b → a = b) ∧ (∀ y, ∃ x, mix64 x = y) :=
  ⟨fun _ _ h => mix64_injective h, mix64_surjective⟩

/-- Reference test vectors from `crates/siphon/src/race.rs:113-115`. -/
theorem mix64_ref_vec1 : mix64 (1#64 * kTokenStride) = 0xe220a8397b1dcdaf#64 := by decide
theorem mix64_ref_vec2 : mix64 (2#64 * kTokenStride) = 0x6e789e6aa1b965f4#64 := by decide
theorem mix64_ref_vec3 : mix64 (3#64 * kTokenStride) = 0x06c45d188009454f#64 := by decide

/-! ## 2. `draw_key` Injectivity & Domain Separation -/

/-- Exact `draw_key` matching `race.cuh:25-29` and `race.rs:28-30`. -/
def drawKey (seed : BitVec 64) (pos : BitVec 32) : BitVec 64 :=
  mix64 (seed ^^^ mix64 (pos.setWidth 64 + kPosSalt))

private theorem xor_left_cancel {a b c : BitVec 64} (h : a ^^^ b = a ^^^ c) : b = c := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h2 := congrArg (fun v => v.getLsbD i) h
  simp only [BitVec.getLsbD_xor] at h2
  revert h2
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> decide

private theorem xor_right_cancel {a b c : BitVec 64} (h : a ^^^ c = b ^^^ c) : a = b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h2 := congrArg (fun v => v.getLsbD i) h
  simp only [BitVec.getLsbD_xor] at h2
  revert h2
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> decide

private theorem add_right_cancel_bv {a b c : BitVec 64} (h : a + c = b + c) : a = b := by
  have h1 := congrArg (fun x => x - c) h
  simpa using h1

private theorem setWidth32_64_injective {p1 p2 : BitVec 32}
    (h : p1.setWidth 64 = p2.setWidth 64) : p1 = p2 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h2 := congrArg (fun v => v.getLsbD i) h
  have hi64 : i < 64 := by omega
  simp [BitVec.getLsbD_setWidth, hi64] at h2
  exact h2

/-- For any fixed `seed`, distinct positions yield distinct draw keys. -/
theorem drawKey_injective_pos (seed : BitVec 64) {p1 p2 : BitVec 32}
    (h : drawKey seed p1 = drawKey seed p2) : p1 = p2 := by
  unfold drawKey at h
  have h1 := mix64_injective h
  have h2 := xor_left_cancel h1
  have h3 := mix64_injective h2
  have h4 := add_right_cancel_bv h3
  exact setWidth32_64_injective h4

/-- For any fixed `pos`, distinct seeds yield distinct draw keys. -/
theorem drawKey_injective_seed (pos : BitVec 32) {s1 s2 : BitVec 64}
    (h : drawKey s1 pos = drawKey s2 pos) : s1 = s2 := by
  unfold drawKey at h
  have h1 := mix64_injective h
  exact xor_right_cancel h1

/-- Per-token noise hash input from `race.cuh:42` and `race.rs:47`. -/
def tokenHash (key : BitVec 64) (tok : BitVec 32) : BitVec 64 :=
  mix64 (key + (tok.setWidth 64 + 1#64) * kTokenStride)

/-- Distinct tokens in the same draw always receive distinct noise hashes. -/
theorem tokenHash_injective_tok (key : BitVec 64) {t1 t2 : BitVec 32}
    (h : tokenHash key t1 = tokenHash key t2) : t1 = t2 := by
  unfold tokenHash at h
  have h1 := mix64_injective h
  have h2 : (t1.setWidth 64 + 1#64) * kTokenStride =
      (t2.setWidth 64 + 1#64) * kTokenStride := by
    have hsub := congrArg (fun x => x - key) h1
    simpa [BitVec.add_comm] using hsub
  have h3 := congrArg (fun x => x * kTokenStrideInv) h2
  simp only [BitVec.mul_assoc, kTokenStride_mul_inv, BitVec.mul_one] at h3
  have h4 := add_right_cancel_bv h3
  exact setWidth32_64_injective h4

/-- Pairwise distinctness of the three rejection-sampling domain-separation salts (`race.cuh:55-57`). -/
theorem salts_pairwise_distinct :
    kAcceptSalt ≠ kAccept2Salt ∧ kAcceptSalt ≠ kResidSalt ∧ kAccept2Salt ≠ kResidSalt := by
  decide

/-- Distinct salts yield distinct hashed RNG outputs for any draw key. -/
theorem salt_domain_separation (key s1 s2 : BitVec 64) (hne : s1 ≠ s2) :
    mix64 (key ^^^ s1) ≠ mix64 (key ^^^ s2) := by
  intro heq
  have h1 := mix64_injective heq
  have h2 := xor_left_cancel h1
  exact hne h2

/-! ## 3. Coupled Exponential-Race Speculative Sampling Losslessness & Determinism -/

section CoupledRace

variable {F : Type u} [OrderedField F]

/-- Deterministic tie-breaking comparator matching `race.rs:88-93` and `sample.cu:111`:
    higher score wins; exact ties go to the smaller token index. -/
def raceBetter {n : Nat} (a b : F × Fin n) : Bool :=
  haveI := OrderedField.decLe (F := F)
  if OrderedField.le a.1 b.1 then
    if OrderedField.le b.1 a.1 then a.2.val < b.2.val else false
  else
    true

/-- Binary max operator under `raceBetter`. -/
def raceMax {n : Nat} (a b : F × Fin n) : F × Fin n :=
  if raceBetter a b then a else b

/-- Strict total order relation corresponding to `raceBetter`. -/
def raceGt {n : Nat} (a b : F × Fin n) : Prop :=
  OrderedField.lt b.1 a.1 ∨ (a.1 = b.1 ∧ a.2.val < b.2.val)

theorem raceBetter_iff_raceGt {n : Nat} (a b : F × Fin n) :
    raceBetter a b = true ↔ raceGt a b := by
  unfold raceBetter raceGt
  haveI := OrderedField.decLe (F := F)
  by_cases h1 : OrderedField.le a.1 b.1
  · by_cases h2 : OrderedField.le b.1 a.1
    · have heq : a.1 = b.1 := OrderedField.le_antisymm h1 h2
      simp only [h1, h2, ↓reduceIte, decide_eq_true_eq]
      constructor
      · intro hlt; exact Or.inr ⟨heq, hlt⟩
      · rintro (hlt | ⟨_, hlt⟩)
        · exfalso; exact hlt.2 heq.symm
        · exact hlt
    · simp only [h1, h2, ↓reduceIte, Bool.false_eq_true, false_iff]
      rintro (hlt | ⟨heq, _⟩)
      · exact h2 hlt.1
      · exact h2 (heq ▸ OrderedField.le_refl b.1)
  · simp only [h1, ↓reduceIte, true_iff]
    exact Or.inl (OrderedField.lt_of_not_le h1)

theorem raceGt_irrefl {n : Nat} (a : F × Fin n) : ¬ raceGt a a := by
  rintro (hlt | ⟨_, hlt⟩)
  · exact OrderedField.lt_irrefl a.1 hlt
  · exact Nat.lt_irrefl a.2.val hlt

theorem raceGt_trans {n : Nat} {a b c : F × Fin n} (h1 : raceGt a b) (h2 : raceGt b c) :
    raceGt a c := by
  rcases h1 with h1 | ⟨heq1, hlt1⟩
  · rcases h2 with h2 | ⟨heq2, _⟩
    · exact Or.inl (OrderedField.lt_trans h2 h1)
    · exact Or.inl (heq2 ▸ h1)
  · rcases h2 with h2 | ⟨heq2, hlt2⟩
    · exact Or.inl (heq1.symm ▸ h2)
    · exact Or.inr ⟨heq1.trans heq2, Nat.lt_trans hlt1 hlt2⟩

theorem raceGt_trichotomy {n : Nat} (a b : F × Fin n) :
    raceGt a b ∨ a = b ∨ raceGt b a := by
  by_cases hab : OrderedField.le a.1 b.1
  · by_cases hba : OrderedField.le b.1 a.1
    · have hfst : a.1 = b.1 := OrderedField.le_antisymm hab hba
      cases Nat.lt_trichotomy a.2.val b.2.val with
      | inl hlt => exact Or.inl (Or.inr ⟨hfst, hlt⟩)
      | inr hge =>
        cases hge with
        | inl heq => exact Or.inr (Or.inl (Prod.ext hfst (Fin.ext heq)))
        | inr hgt => exact Or.inr (Or.inr (Or.inr ⟨hfst.symm, hgt⟩))
    · exact Or.inr (Or.inr (Or.inl (OrderedField.lt_of_not_le hba)))
  · exact Or.inl (Or.inl (OrderedField.lt_of_not_le hab))

theorem raceGt_asymm {n : Nat} {a b : F × Fin n} (h1 : raceGt a b) : ¬ raceGt b a :=
  fun h2 => raceGt_irrefl a (raceGt_trans h1 h2)

theorem raceMax_comm {n : Nat} (a b : F × Fin n) : raceMax a b = raceMax b a := by
  unfold raceMax
  rcases raceGt_trichotomy a b with hab | rfl | hba
  · have h1 : raceBetter a b = true := (raceBetter_iff_raceGt a b).mpr hab
    have h2 : raceBetter b a = false := by
      cases h : raceBetter b a with
      | false => rfl
      | true => exact False.elim (raceGt_asymm hab ((raceBetter_iff_raceGt b a).mp h))
    simp [h1, h2]
  · rfl
  · have h1 : raceBetter b a = true := (raceBetter_iff_raceGt b a).mpr hba
    have h2 : raceBetter a b = false := by
      cases h : raceBetter a b with
      | false => rfl
      | true => exact False.elim (raceGt_asymm hba ((raceBetter_iff_raceGt a b).mp h))
    simp [h1, h2]

theorem raceMax_idem {n : Nat} (a : F × Fin n) : raceMax a a = a := by
  unfold raceMax; split <;> rfl

theorem raceMax_eq_left_of_gt {n : Nat} {a b : F × Fin n} (h : raceGt a b) :
    raceMax a b = a := by
  unfold raceMax
  rw [(raceBetter_iff_raceGt a b).mpr h]
  rfl

theorem raceMax_eq_right_of_gt {n : Nat} {a b : F × Fin n} (h : raceGt b a) :
    raceMax a b = b := by
  rw [raceMax_comm, raceMax_eq_left_of_gt h]

theorem raceMax_assoc {n : Nat} (a b c : F × Fin n) :
    raceMax (raceMax a b) c = raceMax a (raceMax b c) := by
  rcases raceGt_trichotomy a b with hab | rfl | hba
  · rw [raceMax_eq_left_of_gt hab]
    rcases raceGt_trichotomy b c with hbc | rfl | hcb
    · rw [raceMax_eq_left_of_gt hbc, raceMax_eq_left_of_gt (raceGt_trans hab hbc),
          raceMax_eq_left_of_gt hab]
    · rw [raceMax_idem, raceMax_eq_left_of_gt hab]
    · rw [raceMax_eq_right_of_gt hcb]
  · rw [raceMax_idem]
    rcases raceGt_trichotomy a c with hac | rfl | hca
    · rw [raceMax_eq_left_of_gt hac, raceMax_idem]
    · rw [raceMax_idem, raceMax_idem]
    · rw [raceMax_eq_right_of_gt hca, raceMax_eq_right_of_gt hca]
  · rw [raceMax_eq_right_of_gt hba]
    rcases raceGt_trichotomy b c with hbc | rfl | hcb
    · rw [raceMax_eq_left_of_gt hbc, raceMax_eq_right_of_gt hba]
    · rw [raceMax_idem, raceMax_eq_right_of_gt hba]
    · rw [raceMax_eq_right_of_gt hcb, raceMax_eq_right_of_gt (raceGt_trans hcb hba)]

/-- Non-empty list reduction under `raceMax` (models parallel warp/block/cluster reductions). -/
def raceReduce {n : Nat} (head : F × Fin n) (tail : List (F × Fin n)) : F × Fin n :=
  tail.foldl raceMax head

private theorem foldl_raceMax_init {n : Nat} (a b : F × Fin n) (xs : List (F × Fin n)) :
    xs.foldl raceMax (raceMax a b) = raceMax a (xs.foldl raceMax b) := by
  induction xs generalizing a b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl]
    rw [raceMax_assoc, ih]

/-- Reduction order invariance (split/merge independence): splitting the vocabulary across any
    number of blocks/warps (solo decode, batched decode, speculative verify, 32-block race)
    produces the exact same winning `(score, token)` pair. -/
theorem raceReduce_append {n : Nat} (a : F × Fin n) (xs : List (F × Fin n))
    (b : F × Fin n) (ys : List (F × Fin n)) :
    raceReduce a (xs ++ b :: ys) = raceMax (raceReduce a xs) (raceReduce b ys) := by
  unfold raceReduce
  rw [List.foldl_append]
  simp only [List.foldl]
  exact foldl_raceMax_init (xs.foldl raceMax a) b ys

/-- Canonical exponential-race winner over `Fin n` (`n > 0`) for score vector `s` and noise `boost`. -/
def racePickAux {n : Nat} (score : Fin n → F) : (k : Nat) → (hk : k < n) → F × Fin n
  | 0, h0 => (score ⟨0, h0⟩, ⟨0, h0⟩)
  | k + 1, hk =>
    raceMax (racePickAux score k (Nat.lt_of_succ_lt hk)) (score ⟨k + 1, hk⟩, ⟨k + 1, hk⟩)

def racePick {n : Nat} (logits boost : Fin n → F) (hn : 0 < n) : Fin n :=
  (racePickAux (fun i => CommRing.add (logits i) (boost i)) (n - 1) (Nat.sub_lt hn Nat.zero_lt_one)).2

/-- Coupled speculative accept/emit step (`race.cuh` + `sample.cu`):
    draft proposes `dp = racePick d boost`; target computes `tp = racePick t boost`;
    if `dp = tp`, accept `dp`, otherwise emit `tp` directly (zero residual pass). -/
def coupledSpecStep {n : Nat} (draftScore targetScore boost : Fin n → F) (hn : 0 < n) : Fin n :=
  let dp := racePick draftScore boost hn
  let tp := racePick targetScore boost hn
  if dp = tp then dp else tp

/-- **Exact Coupled Speculative Sampling Losslessness (Pointwise):**
    For ANY draft score vector `d` (arbitrary `temp_scale`, top-k/top-p/min-p draft filters,
    or completely mismatched logits), ANY target score vector `t`, and EVERY noise realization
    `boost`, the emitted token equals `racePick t boost` identically! -/
theorem coupled_spec_lossless {n : Nat} (d t boost : Fin n → F) (hn : 0 < n) :
    coupledSpecStep d t boost hn = racePick t boost hn := by
  unfold coupledSpecStep
  dsimp only
  split
  · assumption
  · rfl

/-- **Exact Marginal Distribution Preservation:**
    For any finite distribution of noise realizations `ω : Fin m → F` over `boosts : Fin m → Fin n → F`,
    the probability mass of every token `tok : Fin n` under coupled speculative sampling equals
    its exact target race probability mass. -/
theorem coupled_spec_exact_marginal {n m : Nat} (d t : Fin n → F) (hn : 0 < n)
    (boosts : Fin m → Fin n → F) (ω : Fin m → F) (tok : Fin n) :
    finSum (fun k => if coupledSpecStep d t (boosts k) hn = tok then ω k else CommRing.zero) =
    finSum (fun k => if racePick t (boosts k) hn = tok then ω k else CommRing.zero) := by
  apply finSum_congr
  intro k
  rw [coupled_spec_lossless]

end CoupledRace

/-! ## 4. Beta-Relaxed / Maximal-Coupling Rejection Sampling (`model.rs:593`, `sample.cu:1333`) -/

section BetaRejection

variable {F : Type u} [OrderedField F]

/-- Discrete probability distribution on `Fin n`. -/
def isDist {n : Nat} (p : Fin n → F) : Prop :=
  (∀ i, OrderedField.le CommRing.zero (p i)) ∧ finSum p = CommRing.one

/-- Scaled minimum mass `m_i = min(β * q_i, p_i)`. -/
def betaMin {n : Nat} (p q : Fin n → F) (β : F) (i : Fin n) : F :=
  fmin (CommRing.mul β (q i)) (p i)

/-- Unnormalized residual mass `r_i = max(0, p_i - β * q_i)` (matches `w_p - beta*qp*z_kept`
    divided by `z_kept` in `sample.cu:1333-1335`). -/
def betaResid {n : Nat} (p q : Fin n → F) (β : F) (i : Fin n) : F :=
  fmax CommRing.zero (CommRing.sub (p i) (CommRing.mul β (q i)))

/-- Total acceptance probability `A = (1 / β) * ∑_i min(β * q_i, p_i)`. -/
def betaAcceptProb {n : Nat} (p q : Fin n → F) (β : F) : F :=
  div (finSum (betaMin p q β)) β

/-- Total unnormalized residual mass `Z_r = ∑_i max(0, p_i - β * q_i)`. -/
def betaResidTotal {n : Nat} (p q : Fin n → F) (β : F) : F :=
  finSum (betaResid p q β)

/-- Exact marginal output distribution of beta-relaxed rejection sampling (`sample.cu:1333-1348`):
    - If `Z_r = 0`, all mass is accepted so output is `(1 / β) * min(β * q_i, p_i)` (equals `p_i`).
    - Otherwise, `P_out(i) = (1 / β) * min(β * q_i, p_i) + ((1 - A) / Z_r) * max(0, p_i - β * q_i)`. -/
def betaOutputDist {n : Nat} (p q : Fin n → F) (β : F) (i : Fin n) : F :=
  haveI := OrderedField.decLe (F := F)
  let Z := betaResidTotal p q β
  let A := betaAcceptProb p q β
  if OrderedField.le Z CommRing.zero then
    div (betaMin p q β i) β
  else
    CommRing.add (div (betaMin p q β i) β)
      (CommRing.mul (div (CommRing.sub CommRing.one A) Z) (betaResid p q β i))

theorem betaMin_nonneg {n : Nat} {p q : Fin n → F} {β : F}
    (hp : isDist p) (hq : isDist q) (hβ : OrderedField.le CommRing.zero β) (i : Fin n) :
    OrderedField.le CommRing.zero (betaMin p q β i) :=
  le_fmin (OrderedField.mul_nonneg hβ (hq.1 i)) (hp.1 i)

theorem betaResid_nonneg {n : Nat} (p q : Fin n → F) (β : F) (i : Fin n) :
    OrderedField.le CommRing.zero (betaResid p q β i) :=
  le_fmax_left _ _

/-- Exact pointwise decomposition: `min(β * q_i, p_i) + max(0, p_i - β * q_i) = p_i`. -/
theorem betaMin_add_betaResid {n : Nat} (p q : Fin n → F) (β : F) (i : Fin n) :
    CommRing.add (betaMin p q β i) (betaResid p q β i) = p i :=
  fmin_add_fmax_sub (CommRing.mul β (q i)) (p i)

/-- Exact global conservation law: `β * A + Z_r = 1`. -/
theorem beta_conservation {n : Nat} {p : Fin n → F} (q : Fin n → F) {β : F}
    (hp : isDist p) (hβpos : lt CommRing.zero β) :
    CommRing.add (CommRing.mul β (betaAcceptProb p q β)) (betaResidTotal p q β) = CommRing.one := by
  unfold betaAcceptProb betaResidTotal
  rw [mul_div_cancel_left (ne_of_gt hβpos), ← finSum_add]
  rw [finSum_congr (fun i => betaMin_add_betaResid p q β i)]
  exact hp.2

/-- Total residual mass satisfies `Z_r = 1 - β * A`. -/
theorem betaResidTotal_eq {n : Nat} {p : Fin n → F} (q : Fin n → F) {β : F}
    (hp : isDist p) (hβpos : lt CommRing.zero β) :
    betaResidTotal p q β = CommRing.sub CommRing.one (CommRing.mul β (betaAcceptProb p q β)) := by
  have h := beta_conservation q hp hβpos
  unfold CommRing.sub
  rw [← h, CommRing.add_comm (CommRing.mul β (betaAcceptProb p q β)), CommRing.add_assoc,
      CommRing.add_neg_cancel, CommRing.add_zero]

/-- Acceptance probability bounds: `0 ≤ A ≤ 1`. -/
theorem betaAcceptProb_bounds {n : Nat} {p q : Fin n → F} {β : F}
    (hp : isDist p) (hq : isDist q) (hβpos : lt CommRing.zero β) :
    OrderedField.le CommRing.zero (betaAcceptProb p q β) ∧
    OrderedField.le (betaAcceptProb p q β) CommRing.one := by
  constructor
  · exact div_nonneg (finSum_nonneg (betaMin_nonneg hp hq hβpos.1)) hβpos
  · have hle : OrderedField.le (finSum (betaMin p q β)) β := by
      have h1 : OrderedField.le (finSum (betaMin p q β)) (finSum (fun i => CommRing.mul β (q i))) :=
        finSum_le_finSum (fun i => fmin_le_left _ _)
      rw [finSum_mul_left, hq.2, CommRing.mul_one] at h1
      exact h1
    have h2 := mul_le_mul_of_nonneg_right hle (inv_nonneg hβpos)
    rw [OrderedField.mul_inv_cancel (ne_of_gt hβpos)] at h2
    exact h2

/-- **Validity:** For all `0 < β ≤ 1`, `betaOutputDist p q β` is a proper probability distribution. -/
theorem beta_output_isDist {n : Nat} {p q : Fin n → F} {β : F}
    (hp : isDist p) (hq : isDist q)
    (hβpos : lt CommRing.zero β) (hβle : OrderedField.le β CommRing.one) :
    isDist (betaOutputDist p q β) := by
  have ⟨hA0, hA1⟩ := betaAcceptProb_bounds hp hq hβpos
  have hcons := beta_conservation q hp hβpos
  have hZ0 : OrderedField.le CommRing.zero (betaResidTotal p q β) :=
    finSum_nonneg (betaResid_nonneg p q β)
  haveI := OrderedField.decLe (F := F)
  constructor
  · intro i
    unfold betaOutputDist
    by_cases hZ : OrderedField.le (betaResidTotal p q β) CommRing.zero
    · simp only [hZ, ↓reduceIte]
      exact div_nonneg (betaMin_nonneg hp hq hβpos.1 i) hβpos
    · simp only [hZ, ↓reduceIte]
      have hZpos : lt CommRing.zero (betaResidTotal p q β) := lt_of_not_le hZ
      have h1 : OrderedField.le CommRing.zero (div (betaMin p q β i) β) :=
        div_nonneg (betaMin_nonneg hp hq hβpos.1 i) hβpos
      have h2 : OrderedField.le CommRing.zero
          (CommRing.mul (div (CommRing.sub CommRing.one (betaAcceptProb p q β)) (betaResidTotal p q β))
            (betaResid p q β i)) :=
        OrderedField.mul_nonneg (div_nonneg (sub_nonneg_of_le hA1) hZpos) (betaResid_nonneg p q β i)
      have h3 := add_le_add h1 h2
      rw [CommRing.zero_add] at h3
      exact h3
  · unfold betaOutputDist
    by_cases hZ : OrderedField.le (betaResidTotal p q β) CommRing.zero
    · simp only [hZ, ↓reduceIte]
      have hZeq : betaResidTotal p q β = CommRing.zero := OrderedField.le_antisymm hZ hZ0
      rw [hZeq, CommRing.add_zero] at hcons
      -- From β * A = 1 and β ≤ 1 and A ≤ 1, we get A = 1.
      have hβA_le_A : OrderedField.le (CommRing.mul β (betaAcceptProb p q β)) (betaAcceptProb p q β) := by
        have h := mul_le_mul_of_nonneg_right hβle hA0
        rw [CommRing.one_mul] at h
        exact h
      rw [hcons] at hβA_le_A
      have hAeq : betaAcceptProb p q β = CommRing.one := OrderedField.le_antisymm hA1 hβA_le_A
      unfold div
      rw [finSum_mul_right]
      exact hAeq
    · simp only [hZ, ↓reduceIte]
      have hZpos : lt CommRing.zero (betaResidTotal p q β) := lt_of_not_le hZ
      rw [finSum_add]
      have hfirst : finSum (fun i => div (betaMin p q β i) β) = betaAcceptProb p q β := by
        unfold div betaAcceptProb
        rw [finSum_mul_right]
        rfl
      rw [hfirst, finSum_mul_left]
      change CommRing.add (betaAcceptProb p q β)
        (CommRing.mul (div (CommRing.sub CommRing.one (betaAcceptProb p q β)) (betaResidTotal p q β))
          (betaResidTotal p q β)) = CommRing.one
      rw [mul_div_cancel (ne_of_gt hZpos), CommRing.add_comm, CommRing.sub_add_cancel]

/-- **Exact Losslessness at `β = 1` (Leviathan / Chen Rejection Sampling):**
    When `β = 1`, `betaOutputDist p q 1` equals the target distribution `p` identically
    (for ANY nonnegative/arbitrary draft weight vector `q`)! -/
theorem beta_one_exact {n : Nat} {p q : Fin n → F}
    (hp : isDist p) (i : Fin n) :
    betaOutputDist p q CommRing.one i = p i := by
  have h1pos : lt (CommRing.zero : F) CommRing.one := zero_lt_one
  have hZeq := betaResidTotal_eq q hp h1pos
  rw [CommRing.one_mul] at hZeq
  have hZ0 : OrderedField.le CommRing.zero (betaResidTotal p q CommRing.one) :=
    finSum_nonneg (betaResid_nonneg p q CommRing.one)
  haveI := OrderedField.decLe (F := F)
  unfold betaOutputDist
  by_cases hZ : OrderedField.le (betaResidTotal p q CommRing.one) CommRing.zero
  · simp only [hZ, ↓reduceIte]
    have hZzero : betaResidTotal p q CommRing.one = CommRing.zero :=
      OrderedField.le_antisymm hZ hZ0
    -- Every residual r_j = 0 since r_j ≥ 0 and ∑ r_j = 0
    have hr_all : ∀ j, betaResid p q CommRing.one j = CommRing.zero := by
      have h := eq_of_le_of_finSum_eq
        (f := fun _ : Fin n => (CommRing.zero : F))
        (g := betaResid p q CommRing.one)
        (betaResid_nonneg p q CommRing.one)
        (by rw [finSum_const_zero]; exact hZzero.symm)
      intro j; exact (h j).symm
    have hinv1 : OrderedField.inv (CommRing.one : F) = CommRing.one := by
      have h := OrderedField.mul_inv_cancel (ne_of_gt h1pos)
      rw [CommRing.one_mul] at h; exact h
    unfold div
    rw [hinv1, CommRing.mul_one]
    have hdec := betaMin_add_betaResid p q CommRing.one i
    rw [hr_all i, CommRing.add_zero] at hdec
    exact hdec
  · simp only [hZ, ↓reduceIte]
    have hZne : betaResidTotal p q CommRing.one ≠ CommRing.zero := ne_of_gt (lt_of_not_le hZ)
    have hinv1 : OrderedField.inv (CommRing.one : F) = CommRing.one := by
      have h := OrderedField.mul_inv_cancel (ne_of_gt h1pos)
      rw [CommRing.one_mul] at h; exact h
    have hratio : div (CommRing.sub CommRing.one (betaAcceptProb p q CommRing.one))
        (betaResidTotal p q CommRing.one) = CommRing.one := by
      rw [← hZeq, div_self hZne]
    rw [hratio, CommRing.one_mul]
    unfold div
    rw [hinv1, CommRing.mul_one]
    exact betaMin_add_betaResid p q CommRing.one i

/-- **Zero Out-of-Support Mass (Support Safety):**
    For ALL `0 < β ≤ 1`, any token with zero target probability (`p i = 0`) has
    strictly zero output probability under beta-relaxed rejection sampling. -/
theorem beta_zero_out_of_support {n : Nat} {p q : Fin n → F} {β : F}
    (hq : isDist q) (hβpos : lt CommRing.zero β) {i : Fin n} (hpi : p i = CommRing.zero) :
    betaOutputDist p q β i = CommRing.zero := by
  have hbq : OrderedField.le CommRing.zero (CommRing.mul β (q i)) :=
    OrderedField.mul_nonneg hβpos.1 (hq.1 i)
  have hmin : betaMin p q β i = CommRing.zero := by
    unfold betaMin; rw [hpi, fmin_eq_right hbq]
  have hres : betaResid p q β i = CommRing.zero := by
    unfold betaResid; rw [hpi, CommRing.zero_sub, fmax_eq_left (neg_nonpos_of_nonneg hbq)]
  unfold betaOutputDist
  dsimp only
  haveI := OrderedField.decLe (F := F)
  split
  · unfold div; rw [hmin, CommRing.zero_mul]
  · unfold div; rw [hmin, hres, CommRing.zero_mul, CommRing.mul_zero, CommRing.add_zero]

/-- **Exact Total-Variation Distance Bound (`2 * TV(P_out, p) ≤ 2 * (1 - β) * A ≤ 2 * (1 - β)`):**
    Quantifies the exact distributional deviation of beta-relaxed rejection sampling
    in terms of `(1 - β)`. Note that `L1(P_out, p) = 2 * TV(P_out, p)`. -/
theorem beta_l1_bound {n : Nat} {p q : Fin n → F} {β : F}
    (hp : isDist p) (hq : isDist q)
    (hβpos : lt CommRing.zero β) (hβle : OrderedField.le β CommRing.one) :
    OrderedField.le
      (finSum (fun i => fabs (CommRing.sub (betaOutputDist p q β i) (p i))))
      (CommRing.add (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β))
                    (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β))) := by
  have ⟨hA0, hA1⟩ := betaAcceptProb_bounds hp hq hβpos
  have hcons := beta_conservation q hp hβpos
  have hZeq := betaResidTotal_eq q hp hβpos
  have hZ0 : OrderedField.le CommRing.zero (betaResidTotal p q β) :=
    finSum_nonneg (betaResid_nonneg p q β)
  have h1mβ : OrderedField.le CommRing.zero (CommRing.sub CommRing.one β) := sub_nonneg_of_le hβle
  haveI := OrderedField.decLe (F := F)
  by_cases hZ : OrderedField.le (betaResidTotal p q β) CommRing.zero
  · -- Degenerate case Z_r = 0: β * A = 1 with β ≤ 1, A ≤ 1 forces β = 1, A = 1, P_out = p.
    have hZzero : betaResidTotal p q β = CommRing.zero := OrderedField.le_antisymm hZ hZ0
    rw [hZzero, CommRing.add_zero] at hcons
    have hβA_le_β : OrderedField.le (CommRing.mul β (betaAcceptProb p q β)) β := by
      have h := mul_le_mul_of_nonneg_left hA1 hβpos.1
      rw [CommRing.mul_one] at h; exact h
    rw [hcons] at hβA_le_β
    have hβ1 : β = CommRing.one := OrderedField.le_antisymm hβle hβA_le_β
    subst hβ1
    have hzero : finSum (fun i => fabs (CommRing.sub (betaOutputDist p q CommRing.one i) (p i))) =
        CommRing.zero := by
      rw [finSum_congr (g := fun _ => CommRing.zero) (fun i => by
        rw [beta_one_exact hp i, CommRing.sub_self]
        unfold fabs
        simp [OrderedField.le_refl])]
      exact finSum_const_zero n
    rw [hzero, CommRing.sub_self, CommRing.zero_mul, CommRing.add_zero]
    exact OrderedField.le_refl _
  · -- General case Z_r > 0:
    -- For each i, P_out(i) - p(i) = ((1-β)/β) * m_i - ((1-β)*A / Z_r) * r_i.
    have hZpos : lt CommRing.zero (betaResidTotal p q β) := lt_of_not_le hZ
    have hZne : betaResidTotal p q β ≠ CommRing.zero := ne_of_gt hZpos
    have hβne : β ≠ CommRing.zero := ne_of_gt hβpos
    let c1 : F := div (CommRing.sub CommRing.one β) β
    let c2 : F := div (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β))
                      (betaResidTotal p q β)
    have hc1 : OrderedField.le CommRing.zero c1 := div_nonneg h1mβ hβpos
    have hc2 : OrderedField.le CommRing.zero c2 :=
      div_nonneg (OrderedField.mul_nonneg h1mβ hA0) hZpos
    have hpt : ∀ i,
        OrderedField.le
          (fabs (CommRing.sub (betaOutputDist p q β i) (p i)))
          (CommRing.add (CommRing.mul c1 (betaMin p q β i))
                        (CommRing.mul c2 (betaResid p q β i))) := by
      intro i
      have hdiff : CommRing.sub (betaOutputDist p q β i) (p i) =
          CommRing.sub (CommRing.mul c1 (betaMin p q β i))
                       (CommRing.mul c2 (betaResid p q β i)) := by
        unfold betaOutputDist
        simp only [hZ, ↓reduceIte]
        have hdecomp : p i = CommRing.add (betaMin p q β i) (betaResid p q β i) :=
          (betaMin_add_betaResid p q β i).symm
        -- Rewrite (m_i/β - m_i) = c1 * m_i
        have hm : CommRing.sub (div (betaMin p q β i) β) (betaMin p q β i) =
            CommRing.mul c1 (betaMin p q β i) := by
          unfold c1 div
          rw [CommRing.sub_mul, CommRing.one_mul, CommRing.sub_mul,
              CommRing.mul_comm (betaMin p q β i), OrderedField.mul_inv_cancel hβne,
              CommRing.one_mul]
        -- Rewrite (((1-A)/Z_r) * r_i - r_i) = - (c2 * r_i)
        have hr : CommRing.sub
            (CommRing.mul (div (CommRing.sub CommRing.one (betaAcceptProb p q β)) (betaResidTotal p q β))
              (betaResid p q β i))
            (betaResid p q β i) =
            CommRing.neg (CommRing.mul c2 (betaResid p q β i)) := by
          have hcoef : CommRing.sub
              (div (CommRing.sub CommRing.one (betaAcceptProb p q β)) (betaResidTotal p q β))
              CommRing.one = CommRing.neg c2 := by
            unfold c2 div
            have hnum : CommRing.sub (CommRing.sub CommRing.one (betaAcceptProb p q β))
                (betaResidTotal p q β) =
                CommRing.neg (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β)) := by
              rw [hZeq, CommRing.sub_mul, CommRing.one_mul]
              unfold CommRing.sub
              rw [CommRing.neg_add, CommRing.neg_neg, CommRing.neg_add, CommRing.neg_neg]
              rw [CommRing.add_assoc, CommRing.add_left_comm (CommRing.neg (betaAcceptProb p q β))
                  (CommRing.neg CommRing.one), ← CommRing.add_assoc CommRing.one (CommRing.neg CommRing.one),
                  CommRing.add_neg_cancel, CommRing.zero_add]
            calc
              CommRing.sub (CommRing.mul (CommRing.sub CommRing.one (betaAcceptProb p q β))
                  (OrderedField.inv (betaResidTotal p q β))) CommRing.one
                = CommRing.sub (CommRing.mul (CommRing.sub CommRing.one (betaAcceptProb p q β))
                    (OrderedField.inv (betaResidTotal p q β)))
                    (CommRing.mul (betaResidTotal p q β) (OrderedField.inv (betaResidTotal p q β))) := by
                  rw [OrderedField.mul_inv_cancel hZne]
              _ = CommRing.mul (CommRing.sub (CommRing.sub CommRing.one (betaAcceptProb p q β))
                    (betaResidTotal p q β)) (OrderedField.inv (betaResidTotal p q β)) := by
                  rw [← CommRing.sub_mul]
              _ = CommRing.neg (CommRing.mul (CommRing.mul (CommRing.sub CommRing.one β)
                    (betaAcceptProb p q β)) (OrderedField.inv (betaResidTotal p q β))) := by
                  rw [hnum, CommRing.neg_mul]
          calc
            CommRing.sub
                (CommRing.mul (div (CommRing.sub CommRing.one (betaAcceptProb p q β))
                  (betaResidTotal p q β)) (betaResid p q β i))
                (betaResid p q β i)
              = CommRing.mul
                  (CommRing.sub
                    (div (CommRing.sub CommRing.one (betaAcceptProb p q β)) (betaResidTotal p q β))
                    CommRing.one)
                  (betaResid p q β i) := by rw [CommRing.sub_mul, CommRing.one_mul]
            _ = CommRing.mul (CommRing.neg c2) (betaResid p q β i) := by rw [hcoef]
            _ = CommRing.neg (CommRing.mul c2 (betaResid p q β i)) := CommRing.neg_mul _ _
        -- Combine hm and hr: (a + b) - (m + r) = (a - m) + (b - r)
        rw [hdecomp]
        have hcomb : ∀ a b m r : F,
            CommRing.sub (CommRing.add a b) (CommRing.add m r) =
            CommRing.add (CommRing.sub a m) (CommRing.sub b r) := by
          intro a b m r
          unfold CommRing.sub
          rw [CommRing.neg_add, CommRing.add_assoc, CommRing.add_assoc]
          congr 1
          rw [← CommRing.add_assoc, CommRing.add_comm b (CommRing.neg m), CommRing.add_assoc]
        rw [hcomb, hm, hr]
        rfl
      rw [hdiff]
      exact fabs_sub_le_add
        (OrderedField.mul_nonneg hc1 (betaMin_nonneg hp hq hβpos.1 i))
        (OrderedField.mul_nonneg hc2 (betaResid_nonneg p q β i))
    have hsum := finSum_le_finSum hpt
    rw [finSum_add, finSum_mul_left, finSum_mul_left] at hsum
    -- Simplify c1 * ∑ m_i = (1 - β) * A
    have hterm1 : CommRing.mul c1 (finSum (betaMin p q β)) =
        CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β) := by
      unfold c1 betaAcceptProb div
      rw [CommRing.mul_assoc, CommRing.mul_comm (OrderedField.inv β)]
    -- Simplify c2 * ∑ r_i = (1 - β) * A
    have hterm2 : CommRing.mul c2 (finSum (betaResid p q β)) =
        CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β) := by
      unfold c2
      change CommRing.mul
        (div (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β))
          (betaResidTotal p q β))
        (betaResidTotal p q β) = _
      exact mul_div_cancel hZne
    rw [hterm1, hterm2] at hsum
    exact hsum

/-- Corollary: `L1(P_out, p) ≤ 2 * (1 - β)` (i.e. `TV(P_out, p) ≤ 1 - β`). -/
theorem beta_tv_cor {n : Nat} {p q : Fin n → F} {β : F}
    (hp : isDist p) (hq : isDist q)
    (hβpos : lt CommRing.zero β) (hβle : OrderedField.le β CommRing.one) :
    OrderedField.le
      (finSum (fun i => fabs (CommRing.sub (betaOutputDist p q β i) (p i))))
      (CommRing.add (CommRing.sub CommRing.one β) (CommRing.sub CommRing.one β)) := by
  have ⟨_, hA1⟩ := betaAcceptProb_bounds hp hq hβpos
  have h1mβ := sub_nonneg_of_le hβle
  have hleA : OrderedField.le
      (CommRing.mul (CommRing.sub CommRing.one β) (betaAcceptProb p q β))
      (CommRing.sub CommRing.one β) := by
    have h := mul_le_mul_of_nonneg_left hA1 h1mβ
    rw [CommRing.mul_one] at h; exact h
  exact OrderedField.le_trans (beta_l1_bound hp hq hβpos hβle) (add_le_add hleA hleA)

end BetaRejection

end Siphon.Race
