/-
  Proofs/OnlineSoftmax.lean
  Formal verification of the FlashAttention / QSA online softmax merge monoid.

  Over an abstract ordered field equipped with an exponential homomorphism
  `exp(a + b) = exp(a) * exp(b)`, `exp(0) = 1`, `exp(a) > 0` (requiring ZERO
  transcendental axioms), we prove:
    1. `TileState.merge` is associative and commutative (exact commutative monoid
       when lifted to `Option (TileState F d)`).
    2. Reference softmax attention is shift-invariant (`refAttn xs M1 = refAttn xs M2`).
    3. Folding `merge` over ANY tiling / split `xs ++ ys` (or arbitrary partition
       `chunks`) produces the EXACT same normalized attention output `o / l` as
       full-sequence attention.
-/

import Proofs.Algebra

namespace Siphon.OnlineSoftmax

open Siphon.Algebra
open Siphon.Algebra.CommRing
open Siphon.Algebra.OrderedField

/-- Abstract ordered field with a positive exponential homomorphism `E(a + b) = E(a) * E(b)`. -/
class ExpField (F : Type u) extends OrderedField F where
  exp : F → F
  exp_add : ∀ a b, exp (CommRing.add a b) = CommRing.mul (exp a) (exp b)
  exp_zero : exp CommRing.zero = CommRing.one
  exp_pos : ∀ a, OrderedField.lt CommRing.zero (exp a)

namespace ExpField

variable {F : Type u} [ExpField F]

theorem exp_ne_zero (a : F) : ExpField.exp a ≠ CommRing.zero :=
  ne_of_gt (ExpField.exp_pos a)

theorem exp_neg (a : F) : ExpField.exp (CommRing.neg a) = OrderedField.inv (ExpField.exp a) := by
  have h1 : CommRing.mul (ExpField.exp a) (ExpField.exp (CommRing.neg a)) = CommRing.one := by
    rw [← ExpField.exp_add, CommRing.add_neg_cancel, ExpField.exp_zero]
  have h2 := congrArg (CommRing.mul (OrderedField.inv (ExpField.exp a))) h1
  rw [← CommRing.mul_assoc, inv_mul_cancel (exp_ne_zero a), CommRing.one_mul, CommRing.mul_one] at h2
  exact h2

theorem exp_sub (a b : F) :
    ExpField.exp (CommRing.sub a b) = OrderedField.div (ExpField.exp a) (ExpField.exp b) := by
  unfold CommRing.sub OrderedField.div
  rw [ExpField.exp_add, exp_neg]

/-- Key online-rescaling identity: `exp(m1 - m2) * exp(a - m1) = exp(a - m2)`. -/
theorem exp_rescale (a m1 m2 : F) :
    CommRing.mul (ExpField.exp (CommRing.sub m1 m2)) (ExpField.exp (CommRing.sub a m1)) =
    ExpField.exp (CommRing.sub a m2) := by
  rw [← ExpField.exp_add]
  congr 1
  unfold CommRing.sub
  rw [CommRing.add_comm (CommRing.add m1 (CommRing.neg m2)), CommRing.add_assoc,
      ← CommRing.add_assoc (CommRing.neg m1) m1, CommRing.neg_add_cancel, CommRing.zero_add]

end ExpField

/-! ## 1. Online Softmax Tile Accumulator & Merge Monoid -/

/-- FlashAttention / QSA online softmax tile accumulator `(m, l, o)` for head dimension `d`. -/
structure TileState (F : Type u) (d : Nat) where
  m : F
  l : F
  o : Fin d → F

namespace TileState

variable {F : Type u} [ExpField F] {d : Nat}

omit [ExpField F] in
@[ext]
theorem ext {a b : TileState F d} (hm : a.m = b.m) (hl : a.l = b.l) (ho : a.o = b.o) :
    a = b := by
  cases a; cases b; cases hm; cases hl; cases ho; rfl

/-- Single-key tile `(s, v) ↦ (m = s, l = 1, o = v)`. -/
def singleton (s : F) (v : Fin d → F) : TileState F d :=
  ⟨s, CommRing.one, v⟩

/-- Online softmax merge of two tiles `a` and `b`. -/
def merge (a b : TileState F d) : TileState F d :=
  let m' := fmax a.m b.m
  let ea := ExpField.exp (CommRing.sub a.m m')
  let eb := ExpField.exp (CommRing.sub b.m m')
  ⟨m',
   CommRing.add (CommRing.mul ea a.l) (CommRing.mul eb b.l),
   fun j => CommRing.add (CommRing.mul ea (a.o j)) (CommRing.mul eb (b.o j))⟩

/-- Final normalized attention output `o / l`. -/
def normalize (st : TileState F d) : Fin d → F :=
  fun j => OrderedField.div (st.o j) st.l

/-- **Commutativity of `merge`.** -/
theorem merge_comm (a b : TileState F d) : merge a b = merge b a := by
  unfold merge
  apply TileState.ext
  · exact fmax_comm a.m b.m
  · dsimp only
    rw [fmax_comm a.m b.m, CommRing.add_comm]
  · funext j
    dsimp only
    rw [fmax_comm a.m b.m, CommRing.add_comm]

/-- **Associativity of `merge`:** `(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`. -/
theorem merge_assoc (a b c : TileState F d) :
    merge (merge a b) c = merge a (merge b c) := by
  unfold merge
  dsimp only
  apply TileState.ext
  · exact fmax_assoc a.m b.m c.m
  · rw [CommRing.left_distrib, CommRing.left_distrib]
    rw [← CommRing.mul_assoc, ← CommRing.mul_assoc, ← CommRing.mul_assoc, ← CommRing.mul_assoc]
    rw [ExpField.exp_rescale a.m (fmax a.m b.m) (fmax (fmax a.m b.m) c.m)]
    rw [ExpField.exp_rescale b.m (fmax a.m b.m) (fmax (fmax a.m b.m) c.m)]
    rw [ExpField.exp_rescale b.m (fmax b.m c.m) (fmax a.m (fmax b.m c.m))]
    rw [ExpField.exp_rescale c.m (fmax b.m c.m) (fmax a.m (fmax b.m c.m))]
    rw [fmax_assoc a.m b.m c.m, CommRing.add_assoc]
  · funext j
    dsimp only
    rw [CommRing.left_distrib, CommRing.left_distrib]
    rw [← CommRing.mul_assoc, ← CommRing.mul_assoc, ← CommRing.mul_assoc, ← CommRing.mul_assoc]
    rw [ExpField.exp_rescale a.m (fmax a.m b.m) (fmax (fmax a.m b.m) c.m)]
    rw [ExpField.exp_rescale b.m (fmax a.m b.m) (fmax (fmax a.m b.m) c.m)]
    rw [ExpField.exp_rescale b.m (fmax b.m c.m) (fmax a.m (fmax b.m c.m))]
    rw [ExpField.exp_rescale c.m (fmax b.m c.m) (fmax a.m (fmax b.m c.m))]
    rw [fmax_assoc a.m b.m c.m, CommRing.add_assoc]

/-- Lifted monoid operation on `Option (TileState F d)` with identity `none`. -/
def optMerge : Option (TileState F d) → Option (TileState F d) → Option (TileState F d)
  | none, y => y
  | x, none => x
  | some a, some b => some (merge a b)

theorem optMerge_none_left (x : Option (TileState F d)) : optMerge none x = x := by
  cases x <;> rfl

theorem optMerge_none_right (x : Option (TileState F d)) : optMerge x none = x := by
  cases x <;> rfl

theorem optMerge_comm (x y : Option (TileState F d)) : optMerge x y = optMerge y x := by
  cases x <;> cases y <;> simp [optMerge, merge_comm]

theorem optMerge_assoc (x y z : Option (TileState F d)) :
    optMerge (optMerge x y) z = optMerge x (optMerge y z) := by
  cases x <;> cases y <;> cases z <;> simp [optMerge, merge_assoc]

/-- Online softmax fold over a sequence of `(score, value)` pairs. -/
def evalSeq (xs : List (F × (Fin d → F))) : Option (TileState F d) :=
  xs.foldl (fun acc kv => optMerge acc (some (singleton kv.1 kv.2))) none

private theorem foldl_optMerge_init (init : Option (TileState F d))
    (xs : List (F × (Fin d → F))) :
    xs.foldl (fun acc kv => optMerge acc (some (singleton kv.1 kv.2))) init =
    optMerge init (evalSeq xs) := by
  induction xs generalizing init with
  | nil => simp [evalSeq, optMerge_none_right]
  | cons kv xs ih =>
    simp only [List.foldl, evalSeq]
    rw [ih (optMerge init (some (singleton kv.1 kv.2))),
        ih (optMerge none (some (singleton kv.1 kv.2))),
        optMerge_none_left, optMerge_assoc]

/-- **Split Homomorphism:** `evalSeq (xs ++ ys) = optMerge (evalSeq xs) (evalSeq ys)`. -/
theorem evalSeq_append (xs ys : List (F × (Fin d → F))) :
    evalSeq (xs ++ ys) = optMerge (evalSeq xs) (evalSeq ys) := by
  unfold evalSeq
  rw [List.foldl_append, foldl_optMerge_init]
  rfl

/-- **Arbitrary Multi-Tile Partition Homomorphism:**
    Splitting a sequence into ANY list of tiles `chunks` and merging their tile states
    produces the exact same `TileState` as evaluating `chunks.flatten`. -/
theorem evalSeq_flatten (chunks : List (List (F × (Fin d → F)))) :
    (chunks.map evalSeq).foldl optMerge none = evalSeq chunks.flatten := by
  have haux : ∀ (cs : List (List (F × (Fin d → F)))) (init : Option (TileState F d)),
      (cs.map evalSeq).foldl optMerge init = optMerge init (evalSeq cs.flatten) := by
    intro cs
    induction cs with
    | nil => intro init; simp [evalSeq, optMerge_none_right]
    | cons c rest ih =>
      intro init
      simp only [List.map, List.foldl, List.flatten_cons, evalSeq_append]
      rw [ih (optMerge init (evalSeq c)), optMerge_assoc]
  rw [haux chunks none, optMerge_none_left]

/-! ## 2. Exact Equivalence to Full-Sequence Reference Softmax Attention -/

/-- Full-sequence reference denominator `∑_i exp(s_i - M)` with shift `M`. -/
def refDenom : List (F × (Fin d → F)) → F → F
  | [], _ => CommRing.zero
  | kv :: xs, M => CommRing.add (ExpField.exp (CommRing.sub kv.1 M)) (refDenom xs M)

/-- Full-sequence reference numerator `∑_i exp(s_i - M) * v_i` with shift `M`. -/
def refNumer : List (F × (Fin d → F)) → F → Fin d → F
  | [], _, _ => CommRing.zero
  | kv :: xs, M, j =>
    CommRing.add (CommRing.mul (ExpField.exp (CommRing.sub kv.1 M)) (kv.2 j)) (refNumer xs M j)

/-- Full-sequence reference normalized attention output with shift `M`. -/
def refAttn (xs : List (F × (Fin d → F))) (M : F) (j : Fin d) : F :=
  OrderedField.div (refNumer xs M j) (refDenom xs M)

theorem refDenom_append (xs ys : List (F × (Fin d → F))) (M : F) :
    refDenom (xs ++ ys) M = CommRing.add (refDenom xs M) (refDenom ys M) := by
  induction xs with
  | nil => simp [refDenom, CommRing.zero_add]
  | cons kv xs ih =>
    simp only [List.cons_append, refDenom, ih, CommRing.add_assoc]

theorem refNumer_append (xs ys : List (F × (Fin d → F))) (M : F) (j : Fin d) :
    refNumer (xs ++ ys) M j = CommRing.add (refNumer xs M j) (refNumer ys M j) := by
  induction xs with
  | nil => simp [refNumer, CommRing.zero_add]
  | cons kv xs ih =>
    simp only [List.cons_append, refNumer, ih, CommRing.add_assoc]

theorem refDenom_rescale (xs : List (F × (Fin d → F))) (M1 M2 : F) :
    CommRing.mul (ExpField.exp (CommRing.sub M1 M2)) (refDenom xs M1) = refDenom xs M2 := by
  induction xs with
  | nil => simp [refDenom, CommRing.mul_zero]
  | cons kv xs ih =>
    simp only [refDenom, CommRing.left_distrib, ExpField.exp_rescale, ih]

theorem refNumer_rescale (xs : List (F × (Fin d → F))) (M1 M2 : F) (j : Fin d) :
    CommRing.mul (ExpField.exp (CommRing.sub M1 M2)) (refNumer xs M1 j) = refNumer xs M2 j := by
  induction xs with
  | nil => simp [refNumer, CommRing.mul_zero]
  | cons kv xs ih =>
    simp only [refNumer, CommRing.left_distrib, ← CommRing.mul_assoc,
               ExpField.exp_rescale, ih]

theorem refDenom_nonneg (xs : List (F × (Fin d → F))) (M : F) :
    OrderedField.le CommRing.zero (refDenom xs M) := by
  induction xs with
  | nil => exact OrderedField.le_refl _
  | cons kv xs ih =>
    simp only [refDenom]
    have h := add_le_add (ExpField.exp_pos (CommRing.sub kv.1 M)).1 ih
    rw [CommRing.zero_add] at h
    exact h

theorem refDenom_pos_of_nonempty {xs : List (F × (Fin d → F))} (hne : xs ≠ []) (M : F) :
    OrderedField.lt CommRing.zero (refDenom xs M) := by
  cases xs with
  | nil => exact absurd rfl hne
  | cons kv xs =>
    simp only [refDenom]
    exact add_pos_of_pos_of_nonneg (ExpField.exp_pos _) (refDenom_nonneg xs M)

/-- **Shift Invariance of Softmax Attention:**
    For any non-empty sequence `xs` and ANY two shifts `M1, M2 : F`,
    `refAttn xs M1 = refAttn xs M2`. In particular, max-shifted softmax equals unshifted (`M = 0`) softmax! -/
theorem refAttn_shift_invariant {xs : List (F × (Fin d → F))} (hne : xs ≠ [])
    (M1 M2 : F) (j : Fin d) :
    refAttn xs M1 j = refAttn xs M2 j := by
  unfold refAttn
  rw [← refNumer_rescale xs M1 M2 j, ← refDenom_rescale xs M1 M2]
  have hc : ExpField.exp (CommRing.sub M1 M2) ≠ CommRing.zero := ExpField.exp_ne_zero _
  have hd : refDenom xs M1 ≠ CommRing.zero := ne_of_gt (refDenom_pos_of_nonempty hne M1)
  generalize ExpField.exp (CommRing.sub M1 M2) = c at hc ⊢
  generalize refNumer xs M1 j = num
  generalize refDenom xs M1 = den at hd ⊢
  have hcd : CommRing.mul c den ≠ CommRing.zero := by
    intro h0
    rcases mul_eq_zero_iff.mp h0 with h | h
    · exact hc h
    · exact hd h
  have hinv : OrderedField.inv (CommRing.mul c den) =
      CommRing.mul (OrderedField.inv c) (OrderedField.inv den) := by
    have h1 : CommRing.mul (CommRing.mul c den)
        (CommRing.mul (OrderedField.inv c) (OrderedField.inv den)) = CommRing.one := by
      calc
        CommRing.mul (CommRing.mul c den) (CommRing.mul (OrderedField.inv c) (OrderedField.inv den))
          = CommRing.mul (CommRing.mul c (OrderedField.inv c))
              (CommRing.mul den (OrderedField.inv den)) := by
            rw [CommRing.mul_assoc, CommRing.mul_assoc]
            congr 1
            rw [← CommRing.mul_assoc den, CommRing.mul_comm den (OrderedField.inv c),
                CommRing.mul_assoc]
        _ = CommRing.one := by
            rw [OrderedField.mul_inv_cancel hc, OrderedField.mul_inv_cancel hd, CommRing.one_mul]
    have h2 := congrArg (CommRing.mul (OrderedField.inv (CommRing.mul c den))) h1
    rw [← CommRing.mul_assoc, inv_mul_cancel hcd, CommRing.one_mul, CommRing.mul_one] at h2
    exact h2.symm
  unfold OrderedField.div
  rw [hinv]
  calc
    CommRing.mul num (OrderedField.inv den)
      = CommRing.mul (CommRing.mul CommRing.one num) (OrderedField.inv den) := by
        rw [CommRing.one_mul]
    _ = CommRing.mul (CommRing.mul (CommRing.mul c (OrderedField.inv c)) num)
          (OrderedField.inv den) := by
        rw [OrderedField.mul_inv_cancel hc]
    _ = CommRing.mul (CommRing.mul c num) (CommRing.mul (OrderedField.inv c) (OrderedField.inv den)) := by
        rw [CommRing.mul_assoc, CommRing.mul_assoc, CommRing.mul_assoc]
        congr 1
        rw [← CommRing.mul_assoc (OrderedField.inv c), CommRing.mul_comm (OrderedField.inv c) num,
            CommRing.mul_assoc]

/-- **Online Tile Accumulator Exactness:**
    For every non-empty sequence `xs`, `evalSeq xs = some st` where `st.l = refDenom xs st.m`
    and `st.o = refNumer xs st.m`. -/
theorem evalSeq_matches_ref (xs : List (F × (Fin d → F))) (hne : xs ≠ []) :
    ∃ st : TileState F d,
      evalSeq xs = some st ∧
      st.l = refDenom xs st.m ∧
      (∀ j, st.o j = refNumer xs st.m j) := by
  induction xs with
  | nil => exact absurd rfl hne
  | cons kv rest ih =>
    cases rest with
    | nil =>
      refine ⟨singleton kv.1 kv.2, ?_, ?_, ?_⟩
      · simp [evalSeq, optMerge]
      · simp [singleton, refDenom, CommRing.sub_self, ExpField.exp_zero, CommRing.add_zero]
      · intro j
        simp [singleton, refNumer, CommRing.sub_self, ExpField.exp_zero, CommRing.one_mul,
              CommRing.add_zero]
    | cons kv2 rest2 =>
      have hne_rest : kv2 :: rest2 ≠ [] := List.cons_ne_nil _ _
      obtain ⟨st_r, heval_r, hl_r, ho_r⟩ := ih hne_rest
      have hcons : kv :: kv2 :: rest2 = [kv] ++ (kv2 :: rest2) := rfl
      rw [hcons, evalSeq_append]
      have hsingle : evalSeq [kv] = some (singleton kv.1 kv.2) := by simp [evalSeq, optMerge]
      rw [hsingle, heval_r]
      refine ⟨merge (singleton kv.1 kv.2) st_r, rfl, ?_, ?_⟩
      · unfold merge
        dsimp only
        rw [refDenom_append, hl_r, refDenom_rescale (kv2 :: rest2) st_r.m _]
        simp only [singleton, refDenom, CommRing.mul_one, CommRing.add_zero]
      · intro j
        unfold merge
        dsimp only
        rw [refNumer_append, ho_r j, refNumer_rescale (kv2 :: rest2) st_r.m _ j]
        simp only [singleton, refNumer, CommRing.add_zero]

/-- **Main Theorem — FlashAttention / QSA Tiled Merge Equivalence:**
    Splitting ANY non-empty sequence `xs ++ ys` into tiles (or any multi-tile partition
    `chunks` with `chunks.flatten ≠ []`) and merging via `TileState.merge` yields the
    EXACT same normalized attention output `o / l` as full-sequence attention `refAttn _ 0`! -/
theorem flash_attention_split_exact (xs ys : List (F × (Fin d → F)))
    (hne : xs ++ ys ≠ []) :
    ∃ st : TileState F d,
      optMerge (evalSeq xs) (evalSeq ys) = some st ∧
      st.normalize = refAttn (xs ++ ys) CommRing.zero := by
  obtain ⟨st, heval, hl, ho⟩ := evalSeq_matches_ref (xs ++ ys) hne
  refine ⟨st, ?_, ?_⟩
  · rw [← evalSeq_append, heval]
  · funext j
    unfold normalize
    rw [ho j, hl]
    exact refAttn_shift_invariant hne st.m CommRing.zero j

theorem flash_attention_partition_exact (chunks : List (List (F × (Fin d → F))))
    (hne : chunks.flatten ≠ []) :
    ∃ st : TileState F d,
      (chunks.map evalSeq).foldl optMerge none = some st ∧
      st.normalize = refAttn chunks.flatten CommRing.zero := by
  obtain ⟨st, heval, hl, ho⟩ := evalSeq_matches_ref chunks.flatten hne
  refine ⟨st, ?_, ?_⟩
  · rw [evalSeq_flatten, heval]
  · funext j
    unfold normalize
    rw [ho j, hl]
    exact refAttn_shift_invariant hne st.m CommRing.zero j

end TileState

end Siphon.OnlineSoftmax
