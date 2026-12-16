/-
  Proofs/Algebra.lean
  Minimal, zero-dependency algebraic foundations (`CommRing`, `OrderedField`,
  and finite sums over `Fin n`) built purely on Lean 4 `Init` (no Mathlib).
-/

namespace Siphon.Algebra

/-- Commutative ring with identity. -/
class CommRing (R : Type u) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg_cancel : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)

namespace CommRing

variable {R : Type u} [CommRing R]

def sub (a b : R) : R := add a (neg b)

theorem add_zero (a : R) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add_cancel (a : R) : add (neg a) a = zero := by
  rw [add_comm, add_neg_cancel]

theorem mul_one (a : R) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : R} (h : add a b = add a c) : b = c := by
  have h1 := congrArg (add (neg a)) h
  rw [← add_assoc, ← add_assoc, neg_add_cancel, zero_add, zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : R} (h : add a c = add b c) : a = b := by
  rw [add_comm a c, add_comm b c] at h
  exact add_left_cancel h

theorem mul_zero (a : R) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, zero_add, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : R) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : add a b = zero) : b = neg a := by
  have h' : add a b = add a (neg a) := by rw [h, add_neg_cancel]
  exact add_left_cancel h'

theorem neg_zero : neg (zero : R) = zero :=
  (neg_eq_of_add_eq_zero (zero_add zero)).symm

theorem neg_neg (a : R) : neg (neg a) = a :=
  (neg_eq_of_add_eq_zero (neg_add_cancel a)).symm

theorem neg_add (a b : R) : neg (add a b) = add (neg a) (neg b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [add_assoc, ← add_assoc b (neg a) (neg b), add_comm b (neg a),
      add_assoc (neg a) b (neg b), add_neg_cancel, add_zero, add_neg_cancel]

theorem mul_neg (a b : R) : mul a (neg b) = neg (mul a b) := by
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_neg_cancel, mul_zero]

theorem neg_mul (a b : R) : mul (neg a) b = neg (mul a b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : R) : mul (neg a) (neg b) = mul a b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_self (a : R) : sub a a = zero := add_neg_cancel a

theorem sub_zero (a : R) : sub a zero = a := by
  unfold sub; rw [neg_zero, add_zero]

theorem zero_sub (a : R) : sub zero a = neg a := by
  unfold sub; rw [zero_add]

theorem add_sub_cancel (a b : R) : sub (add a b) b = a := by
  unfold sub; rw [add_assoc, add_neg_cancel, add_zero]

theorem sub_add_cancel (a b : R) : add (sub a b) b = a := by
  unfold sub; rw [add_assoc, neg_add_cancel, add_zero]

theorem mul_sub (a b c : R) : mul a (sub b c) = sub (mul a b) (mul a c) := by
  unfold sub; rw [left_distrib, mul_neg]

theorem sub_mul (a b c : R) : mul (sub a b) c = sub (mul a c) (mul b c) := by
  unfold sub; rw [right_distrib, neg_mul]

theorem neg_sub (a b : R) : neg (sub a b) = sub b a := by
  unfold sub; rw [neg_add, neg_neg, add_comm]

theorem add_left_comm (a b c : R) : add a (add b c) = add b (add a c) := by
  rw [← add_assoc, add_comm a b, add_assoc]

theorem mul_left_comm (a b c : R) : mul a (mul b c) = mul b (mul a c) := by
  rw [← mul_assoc, mul_comm a b, mul_assoc]

end CommRing

instance : CommRing Int where
  zero := 0
  one := 1
  add := Int.add
  neg := Int.neg
  mul := Int.mul
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  add_neg_cancel := Int.add_right_neg
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add

/-- Linearly ordered field (abstracting `ℚ` and `ℝ` without transcendental axioms). -/
class OrderedField (F : Type u) extends CommRing F where
  inv : F → F
  le : F → F → Prop
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  decLe : DecidableRel le
  zero_ne_one : zero ≠ one
  mul_inv_cancel : ∀ {a}, a ≠ zero → mul a (inv a) = one
  inv_zero : inv zero = zero
  add_le_add_left : ∀ {a b}, le a b → ∀ c, le (add c a) (add c b)
  mul_nonneg : ∀ {a b}, le zero a → le zero b → le zero (mul a b)

namespace OrderedField

variable {F : Type u} [OrderedField F]

def lt (a b : F) : Prop := OrderedField.le a b ∧ a ≠ b

def div (a b : F) : F := CommRing.mul a (OrderedField.inv b)

def fmin (a b : F) : F :=
  haveI := OrderedField.decLe (F := F)
  if OrderedField.le a b then a else b

def fmax (a b : F) : F :=
  haveI := OrderedField.decLe (F := F)
  if OrderedField.le a b then b else a

def fabs (a : F) : F :=
  haveI := OrderedField.decLe (F := F)
  if OrderedField.le CommRing.zero a then a else CommRing.neg a

theorem inv_mul_cancel {a : F} (h : a ≠ CommRing.zero) :
    CommRing.mul (OrderedField.inv a) a = CommRing.one := by
  rw [CommRing.mul_comm, OrderedField.mul_inv_cancel h]

theorem div_self {a : F} (h : a ≠ CommRing.zero) : div a a = CommRing.one :=
  OrderedField.mul_inv_cancel h

theorem mul_div_cancel {a b : F} (hb : b ≠ CommRing.zero) :
    CommRing.mul (div a b) b = a := by
  unfold div
  rw [CommRing.mul_assoc, inv_mul_cancel hb, CommRing.mul_one]

theorem mul_div_cancel_left {a b : F} (hb : b ≠ CommRing.zero) :
    CommRing.mul b (div a b) = a := by
  rw [CommRing.mul_comm, mul_div_cancel hb]

theorem div_mul_cancel_left {a b : F} (hb : b ≠ CommRing.zero) :
    div (CommRing.mul b a) b = a := by
  unfold div
  rw [CommRing.mul_comm b a, CommRing.mul_assoc, OrderedField.mul_inv_cancel hb, CommRing.mul_one]

theorem add_le_add_right {a b : F} (h : OrderedField.le a b) (c : F) :
    OrderedField.le (CommRing.add a c) (CommRing.add b c) := by
  rw [CommRing.add_comm a c, CommRing.add_comm b c]
  exact OrderedField.add_le_add_left h c

theorem add_le_add {a b c d : F} (h1 : OrderedField.le a b) (h2 : OrderedField.le c d) :
    OrderedField.le (CommRing.add a c) (CommRing.add b d) :=
  OrderedField.le_trans (add_le_add_right h1 c) (OrderedField.add_le_add_left h2 b)

theorem sub_nonneg_of_le {a b : F} (h : OrderedField.le a b) :
    OrderedField.le CommRing.zero (CommRing.sub b a) := by
  have h1 := add_le_add_right h (CommRing.neg a)
  rw [CommRing.add_neg_cancel] at h1
  exact h1

theorem le_of_sub_nonneg {a b : F} (h : OrderedField.le CommRing.zero (CommRing.sub b a)) :
    OrderedField.le a b := by
  have h1 := add_le_add_right h a
  rw [CommRing.zero_add, CommRing.sub_add_cancel] at h1
  exact h1

theorem neg_nonneg_of_nonpos {a : F} (h : OrderedField.le a CommRing.zero) :
    OrderedField.le CommRing.zero (CommRing.neg a) := by
  have h1 := sub_nonneg_of_le h
  rw [CommRing.zero_sub] at h1
  exact h1

theorem neg_nonpos_of_nonneg {a : F} (h : OrderedField.le CommRing.zero a) :
    OrderedField.le (CommRing.neg a) CommRing.zero := by
  have h1 := add_le_add_right h (CommRing.neg a)
  rw [CommRing.zero_add, CommRing.add_neg_cancel] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : OrderedField.le a b)
    (hc : OrderedField.le CommRing.zero c) :
    OrderedField.le (CommRing.mul c a) (CommRing.mul c b) := by
  apply le_of_sub_nonneg
  rw [← CommRing.mul_sub]
  exact OrderedField.mul_nonneg hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : OrderedField.le a b)
    (hc : OrderedField.le CommRing.zero c) :
    OrderedField.le (CommRing.mul a c) (CommRing.mul b c) := by
  rw [CommRing.mul_comm a c, CommRing.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem lt_irrefl (a : F) : ¬ lt a a := fun ⟨_, hne⟩ => hne rfl

theorem lt_of_le_of_lt {a b c : F} (h1 : OrderedField.le a b) (h2 : lt b c) : lt a c := by
  refine ⟨OrderedField.le_trans h1 h2.1, ?_⟩
  intro heq
  subst heq
  exact h2.2 (OrderedField.le_antisymm h2.1 h1)

theorem lt_of_lt_of_le {a b c : F} (h1 : lt a b) (h2 : OrderedField.le b c) : lt a c := by
  refine ⟨OrderedField.le_trans h1.1 h2, ?_⟩
  intro heq
  subst heq
  exact h1.2 (OrderedField.le_antisymm h1.1 h2)

theorem lt_trans {a b c : F} (h1 : lt a b) (h2 : lt b c) : lt a c :=
  lt_of_le_of_lt h1.1 h2

theorem ne_of_lt {a b : F} (h : lt a b) : a ≠ b := h.2

theorem ne_of_gt {a b : F} (h : lt b a) : a ≠ b := fun heq => h.2 heq.symm

theorem le_of_not_le {a b : F} (h : ¬ OrderedField.le a b) : OrderedField.le b a :=
  (OrderedField.le_total a b).resolve_left h

theorem lt_of_not_le {a b : F} (h : ¬ OrderedField.le a b) : lt b a :=
  ⟨le_of_not_le h, fun heq => h (heq ▸ OrderedField.le_refl b)⟩

theorem zero_lt_one : lt (CommRing.zero : F) CommRing.one := by
  refine ⟨?_, OrderedField.zero_ne_one⟩
  cases OrderedField.le_total (CommRing.zero : F) CommRing.one with
  | inl h => exact h
  | inr h =>
    have hneg : OrderedField.le (CommRing.zero : F) (CommRing.neg CommRing.one) :=
      neg_nonneg_of_nonpos h
    have hsq := OrderedField.mul_nonneg hneg hneg
    rw [CommRing.neg_mul_neg, CommRing.one_mul] at hsq
    exact hsq

theorem zero_le_one : OrderedField.le (CommRing.zero : F) CommRing.one := zero_lt_one.1

theorem mul_pos {a b : F} (ha : lt CommRing.zero a) (hb : lt CommRing.zero b) :
    lt CommRing.zero (CommRing.mul a b) := by
  refine ⟨OrderedField.mul_nonneg ha.1 hb.1, ?_⟩
  intro heq
  have ha' : a ≠ CommRing.zero := fun h => ha.2 h.symm
  have hb' : b ≠ CommRing.zero := fun h => hb.2 h.symm
  have h1 : CommRing.mul (OrderedField.inv a) (CommRing.mul a b) = CommRing.zero := by
    rw [← heq, CommRing.mul_zero]
  rw [← CommRing.mul_assoc, inv_mul_cancel ha', CommRing.one_mul] at h1
  exact hb' h1

theorem inv_pos {a : F} (ha : lt CommRing.zero a) : lt CommRing.zero (OrderedField.inv a) := by
  have ha' : a ≠ CommRing.zero := fun h => ha.2 h.symm
  cases OrderedField.le_total (CommRing.zero : F) (OrderedField.inv a) with
  | inl hle =>
    refine ⟨hle, ?_⟩
    intro h0
    have := OrderedField.mul_inv_cancel ha'
    rw [← h0, CommRing.mul_zero] at this
    exact OrderedField.zero_ne_one this
  | inr hle =>
    have hneg : OrderedField.le CommRing.zero (CommRing.neg (OrderedField.inv a)) :=
      neg_nonneg_of_nonpos hle
    have hmul := OrderedField.mul_nonneg ha.1 hneg
    rw [CommRing.mul_neg, OrderedField.mul_inv_cancel ha'] at hmul
    have hle0 : OrderedField.le (CommRing.one : F) CommRing.zero := by
      have := add_le_add_right hmul CommRing.one
      rw [CommRing.zero_add, CommRing.neg_add_cancel] at this
      exact this
    exact False.elim (OrderedField.zero_ne_one (OrderedField.le_antisymm zero_le_one hle0))

theorem inv_nonneg {a : F} (ha : lt CommRing.zero a) :
    OrderedField.le CommRing.zero (OrderedField.inv a) := (inv_pos ha).1

theorem div_nonneg {a b : F} (ha : OrderedField.le CommRing.zero a) (hb : lt CommRing.zero b) :
    OrderedField.le CommRing.zero (div a b) :=
  OrderedField.mul_nonneg ha (inv_nonneg hb)

theorem div_pos {a b : F} (ha : lt CommRing.zero a) (hb : lt CommRing.zero b) :
    lt CommRing.zero (div a b) :=
  mul_pos ha (inv_pos hb)

theorem fmin_le_left (a b : F) : OrderedField.le (fmin a b) a := by
  unfold fmin
  split
  · exact OrderedField.le_refl a
  · rename_i h; exact le_of_not_le h

theorem fmin_le_right (a b : F) : OrderedField.le (fmin a b) b := by
  unfold fmin
  split
  · assumption
  · exact OrderedField.le_refl b

theorem le_fmin {c a b : F} (ha : OrderedField.le c a) (hb : OrderedField.le c b) :
    OrderedField.le c (fmin a b) := by
  unfold fmin
  split <;> assumption

theorem fmin_comm (a b : F) : fmin a b = fmin b a := by
  apply OrderedField.le_antisymm
  · exact le_fmin (fmin_le_right a b) (fmin_le_left a b)
  · exact le_fmin (fmin_le_right b a) (fmin_le_left b a)

theorem fmax_le {a b c : F} (ha : OrderedField.le a c) (hb : OrderedField.le b c) :
    OrderedField.le (fmax a b) c := by
  unfold fmax
  split <;> assumption

theorem le_fmax_left (a b : F) : OrderedField.le a (fmax a b) := by
  unfold fmax
  split
  · assumption
  · exact OrderedField.le_refl a

theorem le_fmax_right (a b : F) : OrderedField.le b (fmax a b) := by
  unfold fmax
  split
  · exact OrderedField.le_refl b
  · rename_i h; exact le_of_not_le h

theorem fmax_comm (a b : F) : fmax a b = fmax b a := by
  apply OrderedField.le_antisymm
  · exact fmax_le (le_fmax_right b a) (le_fmax_left b a)
  · exact fmax_le (le_fmax_right a b) (le_fmax_left a b)

theorem fmax_assoc (a b c : F) : fmax (fmax a b) c = fmax a (fmax b c) := by
  apply OrderedField.le_antisymm
  · exact fmax_le
      (fmax_le (le_fmax_left a _) (OrderedField.le_trans (le_fmax_left b c) (le_fmax_right a _)))
      (OrderedField.le_trans (le_fmax_right b c) (le_fmax_right a _))
  · exact fmax_le
      (OrderedField.le_trans (le_fmax_left a b) (le_fmax_left _ c))
      (fmax_le (OrderedField.le_trans (le_fmax_right a b) (le_fmax_left _ c)) (le_fmax_right _ c))

theorem fmax_eq_left {a b : F} (h : OrderedField.le b a) : fmax a b = a :=
  OrderedField.le_antisymm (fmax_le (OrderedField.le_refl a) h) (le_fmax_left a b)

theorem fmax_eq_right {a b : F} (h : OrderedField.le a b) : fmax a b = b := by
  rw [fmax_comm]; exact fmax_eq_left h

theorem fmin_eq_left {a b : F} (h : OrderedField.le a b) : fmin a b = a :=
  OrderedField.le_antisymm (fmin_le_left a b) (le_fmin (OrderedField.le_refl a) h)

theorem fmin_eq_right {a b : F} (h : OrderedField.le b a) : fmin a b = b := by
  rw [fmin_comm]; exact fmin_eq_left h

/-- Exact decomposition `p = min(q, p) + max(0, p - q)`. -/
theorem fmin_add_fmax_sub (q p : F) :
    CommRing.add (fmin q p) (fmax CommRing.zero (CommRing.sub p q)) = p := by
  cases OrderedField.le_total q p with
  | inl hqp =>
    rw [fmin_eq_left hqp, fmax_eq_right (sub_nonneg_of_le hqp), CommRing.add_comm,
        CommRing.sub_add_cancel]
  | inr hpq =>
    have hsub : OrderedField.le (CommRing.sub p q) CommRing.zero := by
      have := add_le_add_right hpq (CommRing.neg q)
      rw [CommRing.add_neg_cancel] at this
      exact this
    rw [fmin_eq_right hpq, fmax_eq_left hsub, CommRing.add_zero]

theorem fabs_nonneg (a : F) : OrderedField.le CommRing.zero (fabs a) := by
  unfold fabs
  split
  · assumption
  · rename_i h; exact neg_nonneg_of_nonpos (le_of_not_le h)

theorem fabs_le {a b : F} (h1 : OrderedField.le a b) (h2 : OrderedField.le (CommRing.neg a) b) :
    OrderedField.le (fabs a) b := by
  unfold fabs
  split <;> assumption

/-- For nonnegative `a, b`, `|a - b| ≤ a + b`. -/
theorem fabs_sub_le_add {a b : F} (ha : OrderedField.le CommRing.zero a)
    (hb : OrderedField.le CommRing.zero b) :
    OrderedField.le (fabs (CommRing.sub a b)) (CommRing.add a b) := by
  apply fabs_le
  · unfold CommRing.sub
    exact add_le_add (OrderedField.le_refl a) (OrderedField.le_trans (neg_nonpos_of_nonneg hb) hb)
  · rw [CommRing.neg_sub]
    unfold CommRing.sub
    rw [CommRing.add_comm a b]
    exact add_le_add (OrderedField.le_refl b) (OrderedField.le_trans (neg_nonpos_of_nonneg ha) ha)

theorem add_pos_of_nonneg_of_pos {a b : F} (ha : OrderedField.le CommRing.zero a)
    (hb : lt CommRing.zero b) : lt CommRing.zero (CommRing.add a b) := by
  refine ⟨?_, ?_⟩
  · have := add_le_add ha hb.1
    rw [CommRing.zero_add] at this
    exact this
  · intro heq
    have hle : OrderedField.le b CommRing.zero := by
      have h1 := add_le_add_right ha b
      rw [CommRing.zero_add, ← heq] at h1
      exact h1
    exact hb.2 (OrderedField.le_antisymm hb.1 hle)

theorem add_pos_of_pos_of_nonneg {a b : F} (ha : lt CommRing.zero a)
    (hb : OrderedField.le CommRing.zero b) : lt CommRing.zero (CommRing.add a b) := by
  rw [CommRing.add_comm]
  exact add_pos_of_nonneg_of_pos hb ha

theorem add_pos {a b : F} (ha : lt CommRing.zero a) (hb : lt CommRing.zero b) :
    lt CommRing.zero (CommRing.add a b) :=
  add_pos_of_pos_of_nonneg ha hb.1

theorem mul_eq_zero_iff {a b : F} :
    CommRing.mul a b = CommRing.zero ↔ a = CommRing.zero ∨ b = CommRing.zero := by
  constructor
  · intro h
    by_cases ha : a = CommRing.zero
    · exact Or.inl ha
    · right
      have h1 := congrArg (CommRing.mul (OrderedField.inv a)) h
      rw [← CommRing.mul_assoc, inv_mul_cancel ha, CommRing.one_mul, CommRing.mul_zero] at h1
      exact h1
  · rintro (rfl | rfl)
    · exact CommRing.zero_mul b
    · exact CommRing.mul_zero a

end OrderedField

/-- Finite sum over `Fin n` in any `CommRing`. -/
def finSum {R : Type u} [CommRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => CommRing.zero
  | n + 1, f => CommRing.add (finSum (fun i : Fin n => f i.castSucc)) (f (Fin.last n))

section FinSum

variable {R : Type u} [CommRing R]

theorem finSum_zero : finSum (R := R) (n := 0) f = CommRing.zero := rfl

theorem finSum_succ {n : Nat} (f : Fin (n + 1) → R) :
    finSum f = CommRing.add (finSum (fun i : Fin n => f i.castSucc)) (f (Fin.last n)) := rfl

theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum_succ]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_const_zero (n : Nat) :
    finSum (fun _ : Fin n => (CommRing.zero : R)) = CommRing.zero := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum_succ, ih, CommRing.add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CommRing.add (f i) (g i)) = CommRing.add (finSum f) (finSum g) := by
  induction n with
  | zero => simp only [finSum_zero, CommRing.add_zero]
  | succ n ih =>
    simp only [finSum_succ, ih]
    rw [CommRing.add_assoc, CommRing.add_assoc]
    congr 1
    rw [← CommRing.add_assoc, CommRing.add_comm (finSum (fun i : Fin n => g i.castSucc)),
        CommRing.add_assoc]

theorem finSum_neg {n : Nat} (f : Fin n → R) :
    finSum (fun i => CommRing.neg (f i)) = CommRing.neg (finSum f) := by
  induction n with
  | zero => simp only [finSum_zero, CommRing.neg_zero]
  | succ n ih => simp only [finSum_succ, ih, CommRing.neg_add]

theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum (fun i => CommRing.sub (f i) (g i)) = CommRing.sub (finSum f) (finSum g) := by
  unfold CommRing.sub
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left {n : Nat} (c : R) (f : Fin n → R) :
    finSum (fun i => CommRing.mul c (f i)) = CommRing.mul c (finSum f) := by
  induction n with
  | zero => simp only [finSum_zero, CommRing.mul_zero]
  | succ n ih => simp only [finSum_succ, ih, CommRing.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → R) (c : R) :
    finSum (fun i => CommRing.mul (f i) c) = CommRing.mul (finSum f) c := by
  induction n with
  | zero => simp only [finSum_zero, CommRing.zero_mul]
  | succ n ih => simp only [finSum_succ, ih, CommRing.right_distrib]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → R) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum_zero]
    symm
    exact finSum_const_zero n
  | succ m ih =>
    simp only [finSum_succ, ih]
    rw [← finSum_add]

theorem finSum_le_finSum {F : Type u} [OrderedField F] {n : Nat} {f g : Fin n → F}
    (h : ∀ i, OrderedField.le (f i) (g i)) :
    OrderedField.le (finSum f) (finSum g) := by
  induction n with
  | zero => exact OrderedField.le_refl _
  | succ n ih =>
    simp only [finSum_succ]
    exact OrderedField.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_nonneg {F : Type u} [OrderedField F] {n : Nat} {f : Fin n → F}
    (h : ∀ i, OrderedField.le CommRing.zero (f i)) :
    OrderedField.le CommRing.zero (finSum f) := by
  have h1 := finSum_le_finSum (f := fun _ : Fin n => (CommRing.zero : F)) (g := f) h
  rw [finSum_const_zero] at h1
  exact h1

/-- If `∀ i, f i ≤ g i` and `∑ f = ∑ g`, then `∀ i, f i = g i`. -/
theorem eq_of_le_of_finSum_eq {F : Type u} [OrderedField F] {n : Nat} {f g : Fin n → F}
    (hle : ∀ i, OrderedField.le (f i) (g i)) (heq : finSum f = finSum g) :
    ∀ i, f i = g i := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum_succ] at heq
    have hsum_le : OrderedField.le (finSum (fun i : Fin n => f i.castSucc))
        (finSum (fun i : Fin n => g i.castSucc)) :=
      finSum_le_finSum (fun i => hle i.castSucc)
    have hlast_le : OrderedField.le (f (Fin.last n)) (g (Fin.last n)) := hle (Fin.last n)
    have hlast_eq : f (Fin.last n) = g (Fin.last n) := by
      apply OrderedField.le_antisymm hlast_le
      have h1 : OrderedField.le
          (CommRing.add (finSum (fun i : Fin n => f i.castSucc)) (g (Fin.last n)))
          (CommRing.add (finSum (fun i : Fin n => g i.castSucc)) (g (Fin.last n))) :=
        OrderedField.add_le_add_right hsum_le (g (Fin.last n))
      rw [← heq] at h1
      have h2 := OrderedField.add_le_add_left h1 (CommRing.neg (finSum (fun i : Fin n => f i.castSucc)))
      rw [← CommRing.add_assoc, ← CommRing.add_assoc, CommRing.neg_add_cancel,
          CommRing.zero_add, CommRing.zero_add] at h2
      exact h2
    have hsum_eq : finSum (fun i : Fin n => f i.castSucc) =
        finSum (fun i : Fin n => g i.castSucc) := by
      rw [hlast_eq] at heq
      exact CommRing.add_right_cancel heq
    have hprev := ih (fun i => hle i.castSucc) hsum_eq
    intro i
    refine Fin.lastCases hlast_eq (fun j => hprev j) i

end FinSum

end Siphon.Algebra
