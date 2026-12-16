/-
  Proofs/GdnChunk.lean
  Formal verification of Gated DeltaNet (GDN) Chunked WY / UT Recurrence Equivalence
  and the TreeWY Prefix-Branching Corollary.

  Grounded in:
    - crates/siphon-cuda/src/ops/qwen4/qwen4.cu (lines 2758-2770:
      `qwen4_gdn_chunk64_wy`, `qwen4_gdn_chunk64_state`, `qwen4_gdn_chunk64_out`)

  All theorems hold over ANY commutative ring `R` (requiring zero division/field
  axioms and zero floating-point approximations).
-/

import Proofs.Algebra

namespace Siphon.GdnChunk

open Siphon.Algebra
open Siphon.Algebra.CommRing

/-! ## 1. Linear Algebra Primitives over an Arbitrary `CommRing R` -/

section LinearAlg

variable {R : Type u} [CommRing R]

/-- State matrix `H` of shape `[dk, dv]`. -/
abbrev Mat (R : Type u) (dk dv : Nat) := Fin dk → Fin dv → R

/-- Vector inner product `a · b = ∑_i a_i * b_i`. -/
def vdot {d : Nat} (a b : Fin d → R) : R :=
  finSum (fun i => CommRing.mul (a i) (b i))

/-- Vector-matrix product `(k^T H)_j = ∑_r k_r * H_{r, j}`. -/
def vecMat {dk dv : Nat} (k : Fin dk → R) (H : Mat R dk dv) : Fin dv → R :=
  fun j => finSum (fun r => CommRing.mul (k r) (H r j))

/-- Outer product `(k ⊗ u)_{r, j} = k_r * u_j`. -/
def outer {dk dv : Nat} (k : Fin dk → R) (u : Fin dv → R) : Mat R dk dv :=
  fun r j => CommRing.mul (k r) (u j)

/-- Scalar-matrix product `(g * H)_{r, j} = g * H_{r, j}`. -/
def scaleMat {dk dv : Nat} (g : R) (H : Mat R dk dv) : Mat R dk dv :=
  fun r j => CommRing.mul g (H r j)

/-- Matrix addition `(A + B)_{r, j} = A_{r, j} + B_{r, j}`. -/
def addMat {dk dv : Nat} (A B : Mat R dk dv) : Mat R dk dv :=
  fun r j => CommRing.add (A r j) (B r j)

/-- Zero matrix. -/
def zeroMat (dk dv : Nat) : Mat R dk dv :=
  fun _ _ => CommRing.zero

/-- Scalar-vector product. -/
def scaleVec {d : Nat} (c : R) (v : Fin d → R) : Fin d → R :=
  fun j => CommRing.mul c (v j)

/-- Vector addition / subtraction. -/
def addVec {d : Nat} (a b : Fin d → R) : Fin d → R :=
  fun j => CommRing.add (a j) (b j)

def subVec {d : Nat} (a b : Fin d → R) : Fin d → R :=
  fun j => CommRing.sub (a j) (b j)

theorem vecMat_scaleMat {dk dv : Nat} (k : Fin dk → R) (g : R) (H : Mat R dk dv) (j : Fin dv) :
    vecMat k (scaleMat g H) j = CommRing.mul g (vecMat k H j) := by
  unfold vecMat scaleMat
  rw [← finSum_mul_left]
  apply finSum_congr
  intro r
  rw [CommRing.mul_left_comm]

theorem vecMat_addMat {dk dv : Nat} (k : Fin dk → R) (A B : Mat R dk dv) (j : Fin dv) :
    vecMat k (addMat A B) j = CommRing.add (vecMat k A j) (vecMat k B j) := by
  unfold vecMat addMat
  rw [← finSum_add]
  apply finSum_congr
  intro r
  exact CommRing.left_distrib (k r) (A r j) (B r j)

theorem vecMat_outer {dk dv : Nat} (k1 k2 : Fin dk → R) (u : Fin dv → R) (j : Fin dv) :
    vecMat k1 (outer k2 u) j = CommRing.mul (vdot k1 k2) (u j) := by
  unfold vecMat outer vdot
  rw [← finSum_mul_right]
  apply finSum_congr
  intro r
  rw [CommRing.mul_assoc]

theorem scaleMat_one {dk dv : Nat} (H : Mat R dk dv) : scaleMat CommRing.one H = H := by
  funext r j; unfold scaleMat; exact CommRing.one_mul _

theorem scaleMat_mul {dk dv : Nat} (a b : R) (H : Mat R dk dv) :
    scaleMat a (scaleMat b H) = scaleMat (CommRing.mul a b) H := by
  funext r j; unfold scaleMat; rw [CommRing.mul_assoc]

theorem scaleMat_addMat {dk dv : Nat} (a : R) (A B : Mat R dk dv) :
    scaleMat a (addMat A B) = addMat (scaleMat a A) (scaleMat a B) := by
  funext r j; unfold scaleMat addMat; exact CommRing.left_distrib a (A r j) (B r j)

theorem scaleMat_outer {dk dv : Nat} (a : R) (k : Fin dk → R) (u : Fin dv → R) :
    scaleMat a (outer k u) = outer (scaleVec a k) u := by
  funext r j; unfold scaleMat outer scaleVec; rw [CommRing.mul_assoc]

theorem vecMat_scaleVec {dk dv : Nat} (c : R) (k : Fin dk → R) (H : Mat R dk dv) (j : Fin dv) :
    vecMat (scaleVec c k) H j = CommRing.mul c (vecMat k H j) := by
  unfold vecMat scaleVec
  rw [← finSum_mul_left]
  apply finSum_congr
  intro r
  rw [CommRing.mul_assoc]

theorem vecMat_subVec {dk dv : Nat} (a b : Fin dk → R) (H : Mat R dk dv) (j : Fin dv) :
    vecMat (subVec a b) H j = CommRing.sub (vecMat a H j) (vecMat b H j) := by
  unfold vecMat subVec
  rw [← finSum_sub]
  apply finSum_congr
  intro r
  exact CommRing.sub_mul (a r) (b r) (H r j)

end LinearAlg

/-! ## 2. Sequential Rank-1 Gated DeltaNet Recurrence -/

/-- One token's GDN inputs: per-step decay `g`, update gate `beta`, normalized key `k`, value `v`. -/
structure GdnToken (R : Type u) (dk dv : Nat) where
  g : R
  beta : R
  k : Fin dk → R
  v : Fin dv → R

section GdnEquiv

variable {R : Type u} [CommRing R] {dk dv : Nat}

/-- Single sequential rank-1 Gated DeltaNet state update:
    `H' = g * H + k ⊗ (beta * (v - g * (k^T H)))`. -/
def gdnStep (H : Mat R dk dv) (tok : GdnToken R dk dv) : Mat R dk dv :=
  let u : Fin dv → R := fun j =>
    CommRing.mul tok.beta (CommRing.sub (tok.v j) (CommRing.mul tok.g (vecMat tok.k H j)))
  addMat (scaleMat tok.g H) (outer tok.k u)

/-- Sequential execution of a chunk (list of tokens) starting from state `H`. -/
def gdnSeq (H : Mat R dk dv) (ts : List (GdnToken R dk dv)) : Mat R dk dv :=
  ts.foldl gdnStep H

theorem gdnSeq_nil (H : Mat R dk dv) : gdnSeq H [] = H := rfl

theorem gdnSeq_cons (H : Mat R dk dv) (t : GdnToken R dk dv) (ts : List (GdnToken R dk dv)) :
    gdnSeq H (t :: ts) = gdnSeq (gdnStep H t) ts := rfl

theorem gdnSeq_append (H : Mat R dk dv) (xs ys : List (GdnToken R dk dv)) :
    gdnSeq H (xs ++ ys) = gdnSeq (gdnSeq H xs) ys := by
  unfold gdnSeq
  exact List.foldl_append

/-! ## 3. Chunked WY / UT Representation (Independent of Initial State `H`) -/

/-- A compiled chunk's WY / UT factors `(G_chunk, terms)`:
    - `decay` is the total chunk decay `G_chunk = ∏_i g_i`,
    - each term `(khat, u0, w)` has:
      * `khat` = decay-tailed key `exp(g_C - g_i) * k_i`,
      * `u0`   = `(T * (beta * V))_i` (depends ONLY on chunk tokens, NOT `H`),
      * `w`    = `(T * (beta * exp(g) * K))_i` (depends ONLY on chunk tokens, NOT `H`).

    Matches Stage 1 (`qwen4_gdn_chunk64_wy`) + Stage 2 (`qwen4_gdn_chunk64_state`)
    of `qwen4.cu:2760-2765`! -/
structure WyTerm (R : Type u) (dk dv : Nat) where
  khat : Fin dk → R
  u0 : Fin dv → R
  w : Fin dk → R

structure WyChunk (R : Type u) (dk dv : Nat) where
  decay : R
  terms : List (WyTerm R dk dv)

/-- Empty chunk WY representation (`decay = 1`, zero update terms). -/
def WyChunk.empty : WyChunk R dk dv := ⟨CommRing.one, []⟩

/-- Apply a precomputed WY chunk to ANY initial state `H`:
    `H' = G_chunk * H + ∑_i khat_i ⊗ (u0_i - w_i^T H)`. -/
def WyChunk.apply (ch : WyChunk R dk dv) (H : Mat R dk dv) : Mat R dk dv :=
  ch.terms.foldl
    (fun acc term =>
      let u : Fin dv → R := fun j => CommRing.sub (term.u0 j) (vecMat term.w H j)
      addMat acc (outer term.khat u))
    (scaleMat ch.decay H)

/-- Helper: linear sum of `(k_i · k_new) * v_i` across previous WY terms. -/
private def wyCrossU0 (terms : List (WyTerm R dk dv)) (kNew : Fin dk → R) : Fin dv → R :=
  terms.foldl
    (fun acc term => addVec acc (scaleVec (vdot kNew term.khat) term.u0))
    (fun _ => CommRing.zero)

/-- Helper: linear sum of `(k_i · k_new) * w_i` across previous WY terms. -/
private def wyCrossW (terms : List (WyTerm R dk dv)) (kNew : Fin dk → R) : Fin dk → R :=
  terms.foldl
    (fun acc term => addVec acc (scaleVec (vdot kNew term.khat) term.w))
    (fun _ => CommRing.zero)

/-- Forward-substitution step extending a WY chunk by one token (exact triangular solve of
    `(I + M) * W = W_raw` and `(I + M) * U0 = U_raw`, completely independent of `H`!):
    - `u0_new = beta * (v - g * ∑_{j < i} (k · khat_j) * u0_j)`
    - `w_new  = beta * g * (decay * k - ∑_{j < i} (k · khat_j) * w_j)`
    - Previous `khat_j` are scaled by `g` (`exp_tail`), new term gets `khat = k`. -/
def WyChunk.extend (ch : WyChunk R dk dv) (tok : GdnToken R dk dv) : WyChunk R dk dv :=
  let cU0 := wyCrossU0 ch.terms tok.k
  let cW := wyCrossW ch.terms tok.k
  let u0New : Fin dv → R := fun j =>
    CommRing.mul tok.beta (CommRing.sub (tok.v j) (CommRing.mul tok.g (cU0 j)))
  let wNew : Fin dk → R := fun r =>
    CommRing.mul tok.beta (CommRing.mul tok.g
      (CommRing.sub (CommRing.mul ch.decay (tok.k r)) (cW r)))
  let scaledTerms := ch.terms.map (fun term =>
    { term with khat := scaleVec tok.g term.khat })
  ⟨CommRing.mul tok.g ch.decay, scaledTerms ++ [⟨tok.k, u0New, wNew⟩]⟩

/-- Compile any token chunk into its state-independent WY / UT representation. -/
def buildWyChunk (ts : List (GdnToken R dk dv)) : WyChunk R dk dv :=
  ts.foldl WyChunk.extend WyChunk.empty

/-! ## 4. Proof of Exact Chunked WY / UT Equivalence -/

private theorem foldl_addMat_scale (g : R) (init : Mat R dk dv) (terms : List (WyTerm R dk dv))
    (H : Mat R dk dv) :
    scaleMat g
      (terms.foldl
        (fun acc term =>
          addMat acc (outer term.khat (fun j => CommRing.sub (term.u0 j) (vecMat term.w H j))))
        init) =
    (terms.map (fun term => { term with khat := scaleVec g term.khat })).foldl
      (fun acc term =>
        addMat acc (outer term.khat (fun j => CommRing.sub (term.u0 j) (vecMat term.w H j))))
      (scaleMat g init) := by
  induction terms generalizing init with
  | nil => rfl
  | cons term rest ih =>
    simp only [List.map, List.foldl]
    rw [ih, scaleMat_addMat, scaleMat_outer]

private theorem foldl_vecMat_wy (kNew : Fin dk → R) (init : Mat R dk dv)
    (terms : List (WyTerm R dk dv)) (H : Mat R dk dv)
    (accU0 : Fin dv → R) (accW : Fin dk → R) (j : Fin dv) :
    vecMat kNew
      (terms.foldl
        (fun acc term =>
          addMat acc (outer term.khat (fun l => CommRing.sub (term.u0 l) (vecMat term.w H l))))
        init) j =
    CommRing.add (vecMat kNew init j)
      (CommRing.sub
        (CommRing.sub
          (terms.foldl (fun a term => addVec a (scaleVec (vdot kNew term.khat) term.u0)) accU0 j)
          (accU0 j))
        (CommRing.sub
          (vecMat (terms.foldl (fun a term => addVec a (scaleVec (vdot kNew term.khat) term.w)) accW) H j)
          (vecMat accW H j))) := by
  induction terms generalizing init accU0 accW with
  | nil =>
    simp only [List.foldl, CommRing.sub_self, CommRing.add_zero]
  | cons term rest ih =>
    simp only [List.foldl]
    rw [ih _ (addVec accU0 (scaleVec (vdot kNew term.khat) term.u0))
             (addVec accW (scaleVec (vdot kNew term.khat) term.w))]
    have hinit : vecMat kNew
        (addMat init (outer term.khat (fun l => CommRing.sub (term.u0 l) (vecMat term.w H l)))) j =
        CommRing.add (vecMat kNew init j)
          (CommRing.mul (vdot kNew term.khat) (CommRing.sub (term.u0 j) (vecMat term.w H j))) := by
      rw [vecMat_addMat, vecMat_outer]
    have haccU0 :
        addVec accU0 (scaleVec (vdot kNew term.khat) term.u0) j =
        CommRing.add (accU0 j) (CommRing.mul (vdot kNew term.khat) (term.u0 j)) := rfl
    have haccW :
        vecMat (addVec accW (scaleVec (vdot kNew term.khat) term.w)) H j =
        CommRing.add (vecMat accW H j)
          (CommRing.mul (vdot kNew term.khat) (vecMat term.w H j)) := by
      unfold vecMat addVec scaleVec
      rw [← finSum_mul_left, ← finSum_add]
      apply finSum_congr
      intro r
      rw [CommRing.right_distrib, CommRing.mul_assoc]
    rw [hinit, haccU0, haccW, CommRing.mul_sub]
    generalize vecMat kNew init j = A
    generalize CommRing.mul (vdot kNew term.khat) (term.u0 j) = du
    generalize CommRing.mul (vdot kNew term.khat) (vecMat term.w H j) = dw
    generalize rest.foldl (fun a t => addVec a (scaleVec (vdot kNew t.khat) t.u0))
                 (addVec accU0 (scaleVec (vdot kNew term.khat) term.u0)) j = U
    generalize vecMat (rest.foldl (fun a t => addVec a (scaleVec (vdot kNew t.khat) t.w))
                 (addVec accW (scaleVec (vdot kNew term.khat) term.w))) H j = W
    generalize accU0 j = u0
    generalize vecMat accW H j = w0
    have hsub_add : ∀ x y z : R,
        CommRing.sub x (CommRing.add y z) = CommRing.sub (CommRing.sub x y) z := by
      intro x y z; unfold CommRing.sub; rw [CommRing.neg_add, CommRing.add_assoc]
    rw [hsub_add U u0 du, hsub_add W w0 dw]
    rw [CommRing.add_assoc]
    congr 1
    generalize CommRing.sub U u0 = dU
    generalize CommRing.sub W w0 = dW
    unfold CommRing.sub
    rw [CommRing.neg_add, CommRing.neg_neg]
    calc
      CommRing.add (CommRing.add du (CommRing.neg dw))
        (CommRing.add (CommRing.add dU (CommRing.neg du)) (CommRing.add (CommRing.neg dW) dw))
        = CommRing.add (CommRing.add du (CommRing.neg du))
            (CommRing.add (CommRing.add (CommRing.neg dw) dw) (CommRing.add dU (CommRing.neg dW))) := by
          rw [CommRing.add_assoc du (CommRing.neg dw)]
          rw [CommRing.add_left_comm (CommRing.neg dw) (CommRing.add dU (CommRing.neg du))]
          rw [← CommRing.add_assoc du (CommRing.add dU (CommRing.neg du))]
          rw [CommRing.add_comm dU (CommRing.neg du), ← CommRing.add_assoc du (CommRing.neg du) dU]
          rw [CommRing.add_assoc (CommRing.add du (CommRing.neg du)) dU]
          congr 1
          rw [CommRing.add_left_comm dU (CommRing.neg dw)]
          rw [CommRing.add_comm (CommRing.neg dW) dw, ← CommRing.add_assoc dU dw,
              CommRing.add_comm dU dw, CommRing.add_assoc dw dU,
              ← CommRing.add_assoc (CommRing.neg dw) dw]
      _ = CommRing.add dU (CommRing.neg dW) := by
          rw [CommRing.add_neg_cancel, CommRing.neg_add_cancel, CommRing.zero_add, CommRing.zero_add]

private theorem vecMat_wyApply (ch : WyChunk R dk dv) (H : Mat R dk dv) (kNew : Fin dk → R)
    (j : Fin dv) :
    vecMat kNew (ch.apply H) j =
    CommRing.add
      (CommRing.mul ch.decay (vecMat kNew H j))
      (CommRing.sub (wyCrossU0 ch.terms kNew j) (vecMat (wyCrossW ch.terms kNew) H j)) := by
  unfold WyChunk.apply wyCrossU0 wyCrossW
  rw [foldl_vecMat_wy kNew (scaleMat ch.decay H) ch.terms H (fun _ => CommRing.zero)
      (fun _ => CommRing.zero) j]
  have hzeroW : vecMat (fun _ : Fin dk => (CommRing.zero : R)) H j = CommRing.zero := by
    unfold vecMat
    rw [finSum_congr (g := fun _ => CommRing.zero) (fun r => CommRing.zero_mul (H r j))]
    exact finSum_const_zero dk
  rw [vecMat_scaleMat, CommRing.sub_zero, hzeroW, CommRing.sub_zero]

/-- **One-Step WY Invariant:** Extending a WY chunk by `tok` and applying it to `H`
    equals taking one sequential `gdnStep` from `ch.apply H`! -/
theorem wyChunk_extend_apply (ch : WyChunk R dk dv) (tok : GdnToken R dk dv) (H : Mat R dk dv) :
    (ch.extend tok).apply H = gdnStep (ch.apply H) tok := by
  unfold WyChunk.extend WyChunk.apply gdnStep
  dsimp only
  rw [List.foldl_append]
  simp only [List.foldl]
  rw [← scaleMat_mul tok.g ch.decay H]
  rw [← foldl_addMat_scale tok.g (scaleMat ch.decay H) ch.terms H]
  -- Now the accumulator matches `scaleMat tok.g (ch.apply H)`; show the new delta vectors match!
  change addMat (scaleMat tok.g (ch.apply H))
      (outer tok.k (fun j =>
        CommRing.sub
          (CommRing.mul tok.beta (CommRing.sub (tok.v j) (CommRing.mul tok.g (wyCrossU0 ch.terms tok.k j))))
          (vecMat (fun r => CommRing.mul tok.beta (CommRing.mul tok.g
            (CommRing.sub (CommRing.mul ch.decay (tok.k r)) (wyCrossW ch.terms tok.k r)))) H j))) =
    addMat (scaleMat tok.g (ch.apply H))
      (outer tok.k (fun j =>
        CommRing.mul tok.beta (CommRing.sub (tok.v j) (CommRing.mul tok.g (vecMat tok.k (ch.apply H) j)))))
  apply congrArg (addMat (scaleMat tok.g (ch.apply H)))
  apply congrArg (outer tok.k)
  funext j
  rw [vecMat_wyApply ch H tok.k j]
  have hvecW :
      vecMat (fun r => CommRing.mul tok.beta (CommRing.mul tok.g
        (CommRing.sub (CommRing.mul ch.decay (tok.k r)) (wyCrossW ch.terms tok.k r)))) H j =
      CommRing.mul tok.beta (CommRing.mul tok.g
        (CommRing.sub (CommRing.mul ch.decay (vecMat tok.k H j))
                      (vecMat (wyCrossW ch.terms tok.k) H j))) := by
    unfold vecMat
    rw [← finSum_mul_left ch.decay, ← finSum_sub, ← finSum_mul_left tok.g, ← finSum_mul_left tok.beta]
    apply finSum_congr
    intro r
    dsimp only
    rw [CommRing.mul_assoc, CommRing.mul_assoc, CommRing.sub_mul, CommRing.mul_assoc,
        CommRing.mul_sub, CommRing.mul_sub]
  rw [hvecW]
  -- Simplify both sides to `beta * (v - g * decay * kH - g * cU0 + g * cWH)`
  rw [← CommRing.mul_sub]
  congr 1
  generalize tok.v j = v
  generalize tok.g = g
  generalize CommRing.mul ch.decay (vecMat tok.k H j) = kH
  generalize wyCrossU0 ch.terms tok.k j = cU
  generalize vecMat (wyCrossW ch.terms tok.k) H j = cW
  rw [CommRing.mul_sub, CommRing.left_distrib, CommRing.mul_sub]
  unfold CommRing.sub
  rw [CommRing.neg_add, CommRing.neg_add, CommRing.neg_neg, CommRing.neg_add, CommRing.neg_neg]
  rw [CommRing.add_assoc v]
  congr 1
  exact CommRing.add_left_comm (CommRing.neg (CommRing.mul g cU)) (CommRing.neg (CommRing.mul g kH)) _

/-- **Main Theorem — Chunked WY / UT Recurrence Equivalence:**
    For ANY chunk length `C` (arbitrary `ts : List (GdnToken R dk dv)`), ANY initial state
    `H : Mat R dk dv`, and ANY commutative ring `R`, the state-independent chunked WY/UT
    representation produces the EXACT same recurrent state as `C` sequential GDN steps! -/
theorem gdn_chunk_wy_eq_seq (ts : List (GdnToken R dk dv)) (H : Mat R dk dv) :
    (buildWyChunk ts).apply H = gdnSeq H ts := by
  have haux : ∀ (xs : List (GdnToken R dk dv)) (ch : WyChunk R dk dv),
      (xs.foldl WyChunk.extend ch).apply H = gdnSeq (ch.apply H) xs := by
    intro xs
    induction xs with
    | nil => intro ch; rfl
    | cons tok rest ih =>
      intro ch
      simp only [List.foldl, gdnSeq_cons]
      rw [ih (ch.extend tok), wyChunk_extend_apply]
  have hempty : (WyChunk.empty (R := R) (dk := dk) (dv := dv)).apply H = H := by
    unfold WyChunk.empty WyChunk.apply
    simp only [List.foldl]
    exact scaleMat_one H
  unfold buildWyChunk
  rw [haux ts WyChunk.empty, hempty]

/-- **Multi-Chunk Equivalence (Chunk-64 Prefill Scan):**
    Splitting a long sequence into chunks (e.g., 64-token chunks in `qwen4_gdn_chunk64_*`)
    and scanning `WyChunk.apply` across chunks equals full sequential GDN recurrence. -/
theorem gdn_multichunk_eq_seq (chunks : List (List (GdnToken R dk dv))) (H : Mat R dk dv) :
    chunks.foldl (fun st ch => (buildWyChunk ch).apply st) H = gdnSeq H chunks.flatten := by
  induction chunks generalizing H with
  | nil => rfl
  | cons ch rest ih =>
    simp only [List.foldl, List.flatten_cons, gdnSeq_append]
    rw [gdn_chunk_wy_eq_seq, ih]

/-- **TreeWY Branching / Prefix-Tree Corollary:**
    Two speculative branches `P ++ B1` and `P ++ B2` sharing prefix `P` produce the exact
    same intermediate state `H_P = (buildWyChunk P).apply H`, and applying the branch-local
    WY chunks `buildWyChunk B1` and `buildWyChunk B2` to `H_P` yields the exact sequential
    states of both branches without per-node state copies! -/
theorem gdn_tree_branch_equivalence (H : Mat R dk dv)
    (P B1 B2 : List (GdnToken R dk dv)) :
    let H_P := (buildWyChunk P).apply H
    (buildWyChunk B1).apply H_P = gdnSeq H (P ++ B1) ∧
    (buildWyChunk B2).apply H_P = gdnSeq H (P ++ B2) := by
  dsimp only
  rw [gdnSeq_append, gdnSeq_append, gdn_chunk_wy_eq_seq P H,
      gdn_chunk_wy_eq_seq B1, gdn_chunk_wy_eq_seq B2]
  exact ⟨rfl, rfl⟩

end GdnEquiv

end Siphon.GdnChunk
