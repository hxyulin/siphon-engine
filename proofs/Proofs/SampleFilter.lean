/-
  Proofs/SampleFilter.lean
  Formal verification of Siphon's 3-limb 2^40 fixed-point histogram arithmetic,
  cross-architecture Ada (`kCluster = 1`) vs Blackwell (`kCluster = 8`) bit-exactness,
  and top-k / top-p / min-p filter mathematical invariants.

  Grounded in:
    - crates/siphon-cuda/src/ops/sample/sample.cu (lines 7-26, 48-80, 364-476)
-/

import Proofs.Algebra

namespace Siphon.SampleFilter

open Siphon.Algebra
open Siphon.Algebra.CommRing
open Siphon.Algebra.OrderedField

/-! ## 1. 3-Limb `2^40` Fixed-Point Histogram Overflow-Freedom & Cluster Merge Exactness -/

/-- Exact constants from `sample.cu:49,61,69,77,79,80,381-383`. -/
def kClusterAda : Nat := 1
def kClusterBlackwell : Nat := 8
def kBins : Nat := 2048
def kLimbBits : Nat := 14
def kLimbRadix : Nat := 2 ^ 14
def kLimbMask : Nat := 0x3fff
def kMaxTokens : Nat := 2 ^ 18
def kMassScale : Nat := 2 ^ 40
def kWeightBound : Nat := 2 ^ 42
def kU32Bound : Nat := 2 ^ 32

/-- Exact match to `static_assert(kMaxTokens * 0x3fff < (1ull << 32))` in `sample.cu:80`. -/
theorem limb_sum_no_overflow : kMaxTokens * kLimbMask < kU32Bound := by
  decide

/-- Even the top limb (`w >>> 28`, for any `w < 2^42`) satisfies `w >>> 28 ≤ 0x3fff`. -/
theorem top_limb_le_mask {w : Nat} (hw : w < kWeightBound) : w / 2 ^ 28 ≤ kLimbMask := by
  unfold kWeightBound kLimbMask at *
  omega

/-- A single histogram bin stored as three 14-bit-radix limbs (`sample.cu:369-400`). -/
structure Limb3 where
  l0 : Nat
  l1 : Nat
  l2 : Nat
deriving DecidableEq, Repr

namespace Limb3

def zero : Limb3 := ⟨0, 0, 0⟩

/-- Exact limb decomposition from `sample.cu:381-383`. -/
def encode (w : Nat) : Limb3 :=
  ⟨w % kLimbRadix, (w / kLimbRadix) % kLimbRadix, w / (kLimbRadix * kLimbRadix)⟩

/-- Componentwise limb addition (modeling uncarried 32-bit `atomicAdd` per limb). -/
def add (a b : Limb3) : Limb3 :=
  ⟨a.l0 + b.l0, a.l1 + b.l1, a.l2 + b.l2⟩

/-- Exact reconstruction `Hist::get` from `sample.cu:395-399`. -/
def value (h : Limb3) : Nat :=
  h.l0 + h.l1 * kLimbRadix + h.l2 * (kLimbRadix * kLimbRadix)

theorem encode_value (w : Nat) : (encode w).value = w := by
  unfold encode value kLimbRadix
  dsimp only
  omega

theorem encode_bounds {w : Nat} (hw : w < kWeightBound) :
    (encode w).l0 ≤ kLimbMask ∧ (encode w).l1 ≤ kLimbMask ∧ (encode w).l2 ≤ kLimbMask := by
  unfold encode kLimbRadix kLimbMask kWeightBound at *
  dsimp only
  omega

theorem add_assoc (a b c : Limb3) : add (add a b) c = add a (add b c) := by
  cases a; cases b; cases c
  simp only [add, Nat.add_assoc]

theorem add_comm (a b : Limb3) : add a b = add b a := by
  cases a; cases b
  simp only [add, Nat.add_comm]

theorem zero_add (a : Limb3) : add zero a = a := by
  cases a
  simp only [add, zero, Nat.zero_add]

theorem add_zero (a : Limb3) : add a zero = a := by
  cases a
  simp only [add, zero, Nat.add_zero]

theorem add_value (a b : Limb3) : (add a b).value = a.value + b.value := by
  cases a; cases b
  unfold add value
  simp only [Nat.add_mul]
  omega

/-- Accumulate a list of token weights into a 3-limb bin. -/
def sumList (ws : List Nat) : Limb3 :=
  ws.foldl (fun acc w => add acc (encode w)) zero

private theorem foldl_add_init (init : Limb3) (ws : List Nat) :
    ws.foldl (fun acc w => add acc (encode w)) init = add init (sumList ws) := by
  induction ws generalizing init with
  | nil => simp [sumList, add_zero]
  | cons w ws ih =>
    simp only [List.foldl, sumList]
    rw [ih (add init (encode w)), ih (add zero (encode w)), zero_add, add_assoc]

theorem sumList_append (xs ys : List Nat) :
    sumList (xs ++ ys) = add (sumList xs) (sumList ys) := by
  unfold sumList
  rw [List.foldl_append, foldl_add_init]
  rfl

private theorem list_sum_append (xs ys : List Nat) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

/-- Exact sum theorem: `Hist::get` after accumulating `ws` equals `ws.sum`. -/
theorem sumList_value (ws : List Nat) : (sumList ws).value = ws.sum := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have hcons : w :: ws = [w] ++ ws := rfl
    rw [hcons, sumList_append, add_value, list_sum_append]
    have hsingle : (sumList [w]).value = w := by
      unfold sumList
      simp only [List.foldl, zero_add]
      exact encode_value w
    rw [hsingle, ih]
    simp

/-- Overflow-freedom of every 32-bit limb word for any sequence of `≤ kMaxTokens` weights `< 2^42`. -/
theorem sumList_limbs_fit_u32 (ws : List Nat) (hlen : ws.length ≤ kMaxTokens)
    (hw : ∀ w ∈ ws, w < kWeightBound) :
    (sumList ws).l0 < kU32Bound ∧ (sumList ws).l1 < kU32Bound ∧ (sumList ws).l2 < kU32Bound := by
  have hbound : ∀ (ls : List Nat), (∀ w ∈ ls, w < kWeightBound) →
      (sumList ls).l0 ≤ ls.length * kLimbMask ∧
      (sumList ls).l1 ≤ ls.length * kLimbMask ∧
      (sumList ls).l2 ≤ ls.length * kLimbMask := by
    intro ls
    induction ls with
    | nil =>
      intro _
      simp [sumList, zero]
    | cons w rest ih =>
      intro hmem
      have hcons : w :: rest = [w] ++ rest := rfl
      rw [hcons, sumList_append]
      have ⟨h0, h1, h2⟩ := encode_bounds (hmem w (List.mem_cons_self ..))
      have ⟨r0, r1, r2⟩ := ih (fun x hx => hmem x (List.mem_cons_of_mem _ hx))
      have hsingle : sumList [w] = encode w := by simp [sumList, zero_add]
      rw [hsingle]
      simp only [add, List.length_append, List.length_singleton, Nat.add_mul, Nat.one_mul]
      omega
  have ⟨b0, b1, b2⟩ := hbound ws hw
  have hmul : ws.length * kLimbMask ≤ kMaxTokens * kLimbMask :=
    Nat.mul_le_mul_right kLimbMask hlen
  have hlt := limb_sum_no_overflow
  exact ⟨Nat.lt_of_le_of_lt (Nat.le_trans b0 hmul) hlt,
         Nat.lt_of_le_of_lt (Nat.le_trans b1 hmul) hlt,
         Nat.lt_of_le_of_lt (Nat.le_trans b2 hmul) hlt⟩

/-- 32-bit hardware `BitVec 32` limb accumulator modeling `atomicAdd(&limb[k][bin], ...)`. -/
structure Limb3U32 where
  l0 : BitVec 32
  l1 : BitVec 32
  l2 : BitVec 32
deriving DecidableEq

def Limb3U32.zero : Limb3U32 := ⟨0#32, 0#32, 0#32⟩

def Limb3U32.addWeight (h : Limb3U32) (w : Nat) : Limb3U32 :=
  let e := encode w
  ⟨h.l0 + BitVec.ofNat 32 e.l0, h.l1 + BitVec.ofNat 32 e.l1, h.l2 + BitVec.ofNat 32 e.l2⟩

def Limb3U32.getU64 (h : Limb3U32) : BitVec 64 :=
  h.l0.setWidth 64 + (h.l1.setWidth 64 <<< 14) + (h.l2.setWidth 64 <<< 28)

def Limb3U32.sumList (ws : List Nat) : Limb3U32 :=
  ws.foldl Limb3U32.addWeight Limb3U32.zero

private theorem bv32_sum_toNat (ws : List Nat) (hlen : ws.length ≤ kMaxTokens)
    (hw : ∀ w ∈ ws, w < kWeightBound) :
    (Limb3U32.sumList ws).l0.toNat = (sumList ws).l0 ∧
    (Limb3U32.sumList ws).l1.toNat = (sumList ws).l1 ∧
    (Limb3U32.sumList ws).l2.toNat = (sumList ws).l2 := by
  have haux : ∀ (ls : List Nat) (accU : Limb3U32) (accN : Limb3),
      accU.l0.toNat = accN.l0 → accU.l1.toNat = accN.l1 → accU.l2.toNat = accN.l2 →
      accN.l0 + ls.length * kLimbMask < kU32Bound →
      accN.l1 + ls.length * kLimbMask < kU32Bound →
      accN.l2 + ls.length * kLimbMask < kU32Bound →
      (∀ w ∈ ls, w < kWeightBound) →
      (ls.foldl Limb3U32.addWeight accU).l0.toNat = (ls.foldl (fun a w => add a (encode w)) accN).l0 ∧
      (ls.foldl Limb3U32.addWeight accU).l1.toNat = (ls.foldl (fun a w => add a (encode w)) accN).l1 ∧
      (ls.foldl Limb3U32.addWeight accU).l2.toNat = (ls.foldl (fun a w => add a (encode w)) accN).l2 := by
    intro ls
    induction ls with
    | nil =>
      intro accU accN h0 h1 h2 _ _ _ _
      exact ⟨h0, h1, h2⟩
    | cons w rest ih =>
      intro accU accN h0 h1 h2 hb0 hb1 hb2 hmem
      simp only [List.foldl]
      have ⟨e0, e1, e2⟩ := encode_bounds (hmem w (List.mem_cons_self ..))
      have hlen_cons : (w :: rest).length * kLimbMask = kLimbMask + rest.length * kLimbMask := by
        simp only [List.length_cons, Nat.add_mul, Nat.one_mul, Nat.add_comm]
      rw [hlen_cons] at hb0 hb1 hb2
      have hk : kU32Bound = 2 ^ 32 := rfl
      have hm0 : (encode w).l0 % 2 ^ 32 = (encode w).l0 :=
        Nat.mod_eq_of_lt (by unfold kLimbMask at *; omega)
      have hm1 : (encode w).l1 % 2 ^ 32 = (encode w).l1 :=
        Nat.mod_eq_of_lt (by unfold kLimbMask at *; omega)
      have hm2 : (encode w).l2 % 2 ^ 32 = (encode w).l2 :=
        Nat.mod_eq_of_lt (by unfold kLimbMask at *; omega)
      have hnext0 : (Limb3U32.addWeight accU w).l0.toNat = (add accN (encode w)).l0 := by
        simp only [Limb3U32.addWeight, add, BitVec.toNat_add, BitVec.toNat_ofNat, h0, hm0]
        exact Nat.mod_eq_of_lt (by unfold kU32Bound at *; omega)
      have hnext1 : (Limb3U32.addWeight accU w).l1.toNat = (add accN (encode w)).l1 := by
        simp only [Limb3U32.addWeight, add, BitVec.toNat_add, BitVec.toNat_ofNat, h1, hm1]
        exact Nat.mod_eq_of_lt (by unfold kU32Bound at *; omega)
      have hnext2 : (Limb3U32.addWeight accU w).l2.toNat = (add accN (encode w)).l2 := by
        simp only [Limb3U32.addWeight, add, BitVec.toNat_add, BitVec.toNat_ofNat, h2, hm2]
        exact Nat.mod_eq_of_lt (by unfold kU32Bound at *; omega)
      exact ih (Limb3U32.addWeight accU w) (add accN (encode w))
        hnext0 hnext1 hnext2
        (by simp only [add]; omega) (by simp only [add]; omega) (by simp only [add]; omega)
        (fun x hx => hmem x (List.mem_cons_of_mem _ hx))
  have hmul : ws.length * kLimbMask < kU32Bound :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right kLimbMask hlen) limb_sum_no_overflow
  exact haux ws Limb3U32.zero zero rfl rfl rfl (by simp [zero, hmul])
    (by simp [zero, hmul]) (by simp [zero, hmul]) hw

/-- Hardware `Limb3U32.getU64` produces the exact 64-bit representation of `ws.sum`. -/
theorem limb3U32_getU64_exact (ws : List Nat) (hlen : ws.length ≤ kMaxTokens)
    (hw : ∀ w ∈ ws, w < kWeightBound) :
    (Limb3U32.sumList ws).getU64 = BitVec.ofNat 64 ws.sum := by
  have ⟨h0, h1, h2⟩ := bv32_sum_toNat ws hlen hw
  apply BitVec.eq_of_toNat_eq
  unfold Limb3U32.getU64
  simp only [BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
             Nat.shiftLeft_eq, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (Nat.lt_trans (Limb3U32.sumList ws).l0.isLt (by decide : 2 ^ 32 < 2 ^ 64))]
  rw [Nat.mod_eq_of_lt (Nat.lt_trans (Limb3U32.sumList ws).l1.isLt (by decide : 2 ^ 32 < 2 ^ 64))]
  rw [Nat.mod_eq_of_lt (Nat.lt_trans (Limb3U32.sumList ws).l2.isLt (by decide : 2 ^ 32 < 2 ^ 64))]
  rw [h0, h1, h2]
  have hval := sumList_value ws
  unfold value kLimbRadix at hval
  have hpow : 2 ^ 14 * 2 ^ 14 = 2 ^ 28 := by decide
  rw [hpow] at hval
  rw [← hval]
  simp only [Nat.mod_add_mod, Nat.add_mod_mod]

/-- **Ada (`kCluster = 1`) vs Blackwell (`kCluster = 8`) Bit-Identical Histogram Merge:**
    Merging histograms across any cluster partition `parts` (e.g., 1 block on `sm_89` vs
    8 blocks on `sm_120a`, or any split of `ws`) yields the exact same `BitVec 64` bin total! -/
theorem cluster_merge_bit_identical (parts : List (List Nat))
    (hlen : parts.flatten.length ≤ kMaxTokens)
    (hw : ∀ w ∈ parts.flatten, w < kWeightBound) :
    (parts.map (fun part => (Limb3U32.sumList part).getU64)).foldl (· + ·) 0#64 =
    (Limb3U32.sumList parts.flatten).getU64 := by
  have hsum_fold : ∀ (ps : List (List Nat)) (acc : BitVec 64),
      (ps.map (fun p => BitVec.ofNat 64 p.sum)).foldl (· + ·) acc =
      acc + BitVec.ofNat 64 ps.flatten.sum := by
    intro ps
    induction ps with
    | nil => intro acc; simp
    | cons p rest ih =>
      intro acc
      simp only [List.map, List.foldl, List.flatten_cons, list_sum_append]
      rw [ih (acc + BitVec.ofNat 64 p.sum), BitVec.add_assoc, ← BitVec.ofNat_add]
  have hpart_len_le : ∀ (ps : List (List Nat)) (part : List Nat),
      part ∈ ps → part.length ≤ ps.flatten.length := by
    intro ps
    induction ps with
    | nil => intro _ hmem; cases hmem
    | cons q qs ih =>
      intro part hmem
      simp only [List.flatten_cons, List.length_append]
      cases hmem with
      | head => exact Nat.le_add_right _ _
      | tail _ h => exact Nat.le_trans (ih part h) (Nat.le_add_left _ _)
  have hmap : parts.map (fun part => (Limb3U32.sumList part).getU64) =
      parts.map (fun part => BitVec.ofNat 64 part.sum) := by
    apply List.map_congr_left
    intro part hmem
    have hpart_len : part.length ≤ kMaxTokens :=
      Nat.le_trans (hpart_len_le parts part hmem) hlen
    have hpart_w : ∀ w ∈ part, w < kWeightBound := by
      intro w hw_part
      apply hw w
      exact List.mem_flatten.mpr ⟨part, hmem, hw_part⟩
    exact limb3U32_getU64_exact part hpart_len hpart_w
  rw [hmap, hsum_fold, BitVec.zero_add]
  exact (limb3U32_getU64_exact parts.flatten hlen hw).symm

end Limb3

/-! ## 2. Top-k / Top-p / Min-p Filter Invariants (`sample.cu:7-11`) -/

section Filters

variable {F : Type u} [OrderedField F]

/-- Number of tokens in `Fin n` satisfying predicate `P`. -/
def finCount {n : Nat} (P : Fin n → Prop) [DecidablePred P] : Nat :=
  (List.finRange n).countP (fun i => decide (P i))

theorem finCount_zero_of_all_false {n : Nat} {P : Fin n → Prop} [DecidablePred P]
    (h : ∀ i, ¬ P i) : finCount P = 0 := by
  unfold finCount
  rw [List.countP_eq_zero]
  intro i _
  simp [h i]

theorem finCount_congr {n : Nat} {P Q : Fin n → Prop} [DecidablePred P] [DecidablePred Q]
    (h : ∀ i, P i ↔ Q i) : finCount P = finCount Q := by
  unfold finCount
  have heq : (fun i => decide (P i)) = (fun i => decide (Q i)) := by
    funext i
    simp [h i]
  rw [heq]

/-- Strict logit comparison (`logits j > logits i`). -/
def logitGt {n : Nat} (logits : Fin n → F) (j i : Fin n) : Prop :=
  OrderedField.lt (logits i) (logits j)

instance instDecidableLogitGt {n : Nat} (logits : Fin n → F) (j i : Fin n) :
    Decidable (logitGt logits j i) := by
  haveI := OrderedField.decLe (F := F)
  unfold logitGt OrderedField.lt
  by_cases h1 : OrderedField.le (logits i) (logits j)
  · by_cases h2 : OrderedField.le (logits j) (logits i)
    · exact isFalse (fun ⟨_, hne⟩ => hne (OrderedField.le_antisymm h1 h2))
    · exact isTrue ⟨h1, fun heq => h2 (heq ▸ OrderedField.le_refl _)⟩
  · exact isFalse (fun ⟨hle, _⟩ => h1 hle)

/-- Top-k filter (`sample.cu:8`): keeps every token whose logit is at least the `k`-th largest
    (ties kept), i.e. strictly fewer than `k` tokens have a strictly larger logit. -/
def keepTopK {n : Nat} (logits : Fin n → F) (k : Nat) (i : Fin n) : Prop :=
  finCount (fun j => logitGt logits j i) < k

/-- Sum of `probs j` over tokens `j` satisfying predicate `P` (decidable). -/
def maskedSum {n : Nat} (probs : Fin n → F) (P : Fin n → Prop) [DecidablePred P] : F :=
  finSum (fun j => if P j then probs j else CommRing.zero)

theorem maskedSum_zero_of_all_false {n : Nat} (probs : Fin n → F) (P : Fin n → Prop)
    [DecidablePred P] (h : ∀ j, ¬ P j) : maskedSum probs P = CommRing.zero := by
  unfold maskedSum
  rw [finSum_congr (g := fun _ => CommRing.zero) (fun j => by simp [h j])]
  exact finSum_const_zero n

theorem maskedSum_congr {n : Nat} (probs : Fin n → F) {P Q : Fin n → Prop}
    [DecidablePred P] [DecidablePred Q] (h : ∀ j, P j ↔ Q j) :
    maskedSum probs P = maskedSum probs Q := by
  unfold maskedSum
  apply finSum_congr
  intro j
  by_cases hp : P j
  · simp [hp, (h j).mp hp]
  · simp [hp, mt (h j).mpr hp]

/-- Top-p filter (`sample.cu:9-10`): among tokens kept by `prev`, keeps every token whose
    strictly larger surviving tokens hold strictly less than share `p` of the surviving mass. -/
def keepTopP {n : Nat} (logits probs : Fin n → F) (p : F)
    (prev : Fin n → Prop) [DecidablePred prev] (i : Fin n) : Prop :=
  prev i ∧
  OrderedField.lt
    (maskedSum probs (fun j => prev j ∧ logitGt logits j i))
    (CommRing.mul p (maskedSum probs prev))

/-- Min-p filter (`sample.cu:11`): among tokens kept by `prev`, keeps tokens whose probability
    is at least `min_p * maxProb`. -/
def keepMinP {n : Nat} (probs : Fin n → F) (minP maxProb : F)
    (prev : Fin n → Prop) (i : Fin n) : Prop :=
  prev i ∧ OrderedField.le (CommRing.mul minP maxProb) (probs i)

/-- **Top-k Argmax Survival:** The argmax token is ALWAYS kept by top-k for any `k ≥ 1`. -/
theorem topK_keeps_argmax {n : Nat} {logits : Fin n → F} {k : Nat} (hk : 1 ≤ k)
    {imax : Fin n} (hmax : ∀ j, OrderedField.le (logits j) (logits imax)) :
    keepTopK logits k imax := by
  unfold keepTopK
  have h0 : finCount (fun j => logitGt logits j imax) = 0 := by
    apply finCount_zero_of_all_false
    intro j hgt
    exact hgt.2 (OrderedField.le_antisymm hgt.1 (hmax j))
  rw [h0]
  omega

/-- **Top-p Argmax Survival:** If `imax` is in `prev` with positive probability and all
    probabilities are nonnegative, `imax` is ALWAYS kept by top-p for any `p > 0`. -/
theorem topP_keeps_argmax {n : Nat} {logits probs : Fin n → F} {p : F}
    {prev : Fin n → Prop} [DecidablePred prev]
    (hp : OrderedField.lt CommRing.zero p)
    (hprobs_nonneg : ∀ j, OrderedField.le CommRing.zero (probs j))
    {imax : Fin n} (hprev : prev imax)
    (hprob_pos : OrderedField.lt CommRing.zero (probs imax))
    (hmax : ∀ j, OrderedField.le (logits j) (logits imax)) :
    keepTopP logits probs p prev imax := by
  refine ⟨hprev, ?_⟩
  have h0 : maskedSum probs (fun j => prev j ∧ logitGt logits j imax) = CommRing.zero := by
    apply maskedSum_zero_of_all_false
    intro j ⟨_, hgt⟩
    exact hgt.2 (OrderedField.le_antisymm hgt.1 (hmax j))
  rw [h0]
  -- Show maskedSum probs prev > 0 because term `imax` is > 0 and all others ≥ 0
  have hmass_pos : OrderedField.lt CommRing.zero (maskedSum probs prev) := by
    unfold maskedSum
    have hge : OrderedField.le (probs imax)
        (finSum (fun j => if prev j then probs j else CommRing.zero)) := by
      have hind : ∀ (m : Nat) (f : Fin m → F) (idx : Fin m),
          (∀ j, OrderedField.le CommRing.zero (f j)) → OrderedField.le (f idx) (finSum f) := by
        intro m
        induction m with
        | zero => intro _ idx _; exact Fin.elim0 idx
        | succ m ih =>
          intro f idx hnn
          simp only [finSum_succ]
          refine Fin.lastCases ?_ ?_ idx
          · have hprev_nn : OrderedField.le CommRing.zero (finSum (fun j : Fin m => f j.castSucc)) :=
              finSum_nonneg (fun j => hnn j.castSucc)
            have h := OrderedField.add_le_add_right hprev_nn (f (Fin.last m))
            rw [CommRing.zero_add] at h
            exact h
          · intro j
            have hrec := ih (fun k : Fin m => f k.castSucc) j (fun k => hnn k.castSucc)
            have h := OrderedField.add_le_add hrec (hnn (Fin.last m))
            rw [CommRing.add_zero] at h
            exact h
      have hterm := hind n (fun j => if prev j then probs j else CommRing.zero) imax (fun j => by
        by_cases hj : prev j <;> simp [hj, hprobs_nonneg j, OrderedField.le_refl])
      simpa [hprev] using hterm
    exact OrderedField.lt_of_lt_of_le hprob_pos hge
  exact OrderedField.mul_pos hp hmass_pos

/-- **Min-p Argmax Survival:** The argmax token (achieving `maxProb`) is ALWAYS kept by
    min-p for any `minP ≤ 1` (with `maxProb ≥ 0`). -/
theorem minP_keeps_argmax {n : Nat} {probs : Fin n → F} {minP maxProb : F}
    {prev : Fin n → Prop}
    (hminP : OrderedField.le minP CommRing.one)
    (hmaxProb_nn : OrderedField.le CommRing.zero maxProb)
    {imax : Fin n} (hprev : prev imax) (hprob_max : probs imax = maxProb) :
    keepMinP probs minP maxProb prev imax := by
  refine ⟨hprev, ?_⟩
  rw [hprob_max]
  have h := OrderedField.mul_le_mul_of_nonneg_right hminP hmaxProb_nn
  rw [CommRing.one_mul] at h
  exact h

/-- **Tie-Preservation (Top-k):** Tokens with equal logits are kept or dropped together. -/
theorem topK_preserves_ties {n : Nat} (logits : Fin n → F) (k : Nat) {i j : Fin n}
    (heq : logits i = logits j) :
    keepTopK logits k i ↔ keepTopK logits k j := by
  unfold keepTopK
  have hcnt : finCount (fun t => logitGt logits t i) = finCount (fun t => logitGt logits t j) := by
    apply finCount_congr
    intro t
    unfold logitGt
    rw [heq]
  rw [hcnt]

/-- **Tie-Preservation (Top-p):** Tokens with equal logits (kept together by `prev`) are kept
    or dropped together by top-p. -/
theorem topP_preserves_ties {n : Nat} (logits probs : Fin n → F) (p : F)
    (prev : Fin n → Prop) [DecidablePred prev] {i j : Fin n}
    (hprev : prev i ↔ prev j) (heq : logits i = logits j) :
    keepTopP logits probs p prev i ↔ keepTopP logits probs p prev j := by
  unfold keepTopP
  have hsum : maskedSum probs (fun t => prev t ∧ logitGt logits t i) =
      maskedSum probs (fun t => prev t ∧ logitGt logits t j) := by
    apply maskedSum_congr
    intro t
    unfold logitGt
    rw [heq]
  rw [hprev, hsum]

/-- **Tie-Preservation (Min-p):** Tokens with equal probabilities (kept together by `prev`) are
    kept or dropped together by min-p. -/
theorem minP_preserves_ties {n : Nat} (probs : Fin n → F) (minP maxProb : F)
    (prev : Fin n → Prop) {i j : Fin n}
    (hprev : prev i ↔ prev j) (heq : probs i = probs j) :
    keepMinP probs minP maxProb prev i ↔ keepMinP probs minP maxProb prev j := by
  unfold keepMinP
  rw [hprev, heq]

/-- **Stage Monotonicity:** Every filter stage's kept set is a subset of the previous stage's. -/
theorem topP_subset_prev {n : Nat} (logits probs : Fin n → F) (p : F)
    (prev : Fin n → Prop) [DecidablePred prev] (i : Fin n) :
    keepTopP logits probs p prev i → prev i := fun h => h.1

theorem minP_subset_prev {n : Nat} (probs : Fin n → F) (minP maxProb : F)
    (prev : Fin n → Prop) (i : Fin n) :
    keepMinP probs minP maxProb prev i → prev i := fun h => h.1

/-- Parameter monotonicity for all three filters. -/
theorem topK_mono {n : Nat} (logits : Fin n → F) {k1 k2 : Nat} (hk : k1 ≤ k2) (i : Fin n) :
    keepTopK logits k1 i → keepTopK logits k2 i :=
  fun h => Nat.lt_of_lt_of_le h hk

theorem topP_mono {n : Nat} (logits probs : Fin n → F) {p1 p2 : F}
    (hp : OrderedField.le p1 p2) (hprobs_nn : ∀ j, OrderedField.le CommRing.zero (probs j))
    (prev : Fin n → Prop) [DecidablePred prev] (i : Fin n) :
    keepTopP logits probs p1 prev i → keepTopP logits probs p2 prev i := by
  rintro ⟨hprev, hlt⟩
  refine ⟨hprev, OrderedField.lt_of_lt_of_le hlt ?_⟩
  have hmass_nn : OrderedField.le CommRing.zero (maskedSum probs prev) :=
    finSum_nonneg (fun j => by by_cases hj : prev j <;> simp [hj, hprobs_nn j, OrderedField.le_refl])
  exact OrderedField.mul_le_mul_of_nonneg_right hp hmass_nn

theorem minP_antitone {n : Nat} (probs : Fin n → F) {m1 m2 maxProb : F}
    (hm : OrderedField.le m2 m1) (hmaxProb_nn : OrderedField.le CommRing.zero maxProb)
    (prev : Fin n → Prop) (i : Fin n) :
    keepMinP probs m1 maxProb prev i → keepMinP probs m2 maxProb prev i := by
  rintro ⟨hprev, hle⟩
  refine ⟨hprev, OrderedField.le_trans (OrderedField.mul_le_mul_of_nonneg_right hm hmaxProb_nn) hle⟩

/-- **Full vLLM / Siphon Filter Pipeline (`top-k → top-p → min-p`):**
    Combines argmax survival (non-emptiness), tie-preservation, and monotonicity. -/
theorem pipeline_invariants {n : Nat} {logits probs : Fin n → F} {k : Nat} {p minP maxProb : F}
    [DecidablePred (keepTopK logits k)]
    [DecidablePred (keepTopP logits probs p (keepTopK logits k))]
    (hk : 1 ≤ k) (hp : OrderedField.lt CommRing.zero p) (hminP : OrderedField.le minP CommRing.one)
    (hprobs_nn : ∀ j, OrderedField.le CommRing.zero (probs j))
    (hmaxProb_nn : OrderedField.le CommRing.zero maxProb)
    {imax : Fin n} (hmax : ∀ j, OrderedField.le (logits j) (logits imax))
    (hprob_pos : OrderedField.lt CommRing.zero (probs imax))
    (hprob_max : probs imax = maxProb) :
    let s1 := keepTopK logits k
    let s2 := keepTopP logits probs p s1
    let s3 := keepMinP probs minP maxProb s2
    s3 imax ∧
    (∀ i, s3 i → s2 i) ∧
    (∀ i, s2 i → s1 i) ∧
    (∀ i j, logits i = logits j → probs i = probs j → (s3 i ↔ s3 j)) := by
  intro s1 s2 s3
  have hk_max : s1 imax := topK_keeps_argmax hk hmax
  have hp_max : s2 imax := topP_keeps_argmax hp hprobs_nn hk_max hprob_pos hmax
  have hm_max : s3 imax := minP_keeps_argmax hminP hmaxProb_nn hp_max hprob_max
  refine ⟨hm_max, fun _ h => h.1, fun _ h => h.1, ?_⟩
  intro i j hlog hpr
  have h1 : s1 i ↔ s1 j := topK_preserves_ties logits k hlog
  have h2 : s2 i ↔ s2 j := topP_preserves_ties logits probs p s1 h1 hlog
  exact minP_preserves_ties probs minP maxProb s2 h2 hpr

end Filters

end Siphon.SampleFilter
