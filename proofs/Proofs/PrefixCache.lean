/-
  Proofs/PrefixCache.lean
  Formal verification of Siphon's `StateRecoverability` bounded meet-semilattice
  and the Round 3 live-slot KV-skip optimization (`kv_live` / `mtp_kv_live`) in
  `crates/siphon-cuda/src/qwen4/model.rs`.

  Grounded in:
    - crates/siphon/src/state_contract.rs (lines 80-175)
    - crates/siphon-cuda/src/qwen4/prefix_cache.rs (lines 116-120)
    - crates/siphon-cuda/src/qwen4/model.rs (lines 13976-14029)
-/

namespace Siphon.PrefixCache

/-! ## 1. Bounded Meet-Semilattice of `StateRecoverability` -/

/-- Three-level recoverability lattice (`Truncatable ≥ SnapshotOnly ≥ None`). -/
inductive Recoverability3 where
  | truncatable
  | snapshotOnly
  | none
deriving DecidableEq, Repr

namespace Recoverability3

/-- Meet operation (`R_a ∩ R_b`): keeps the strictest recoverability guarantee. -/
def intersect : Recoverability3 → Recoverability3 → Recoverability3
  | .none, _ => .none
  | _, .none => .none
  | .snapshotOnly, _ => .snapshotOnly
  | _, .snapshotOnly => .snapshotOnly
  | .truncatable, .truncatable => .truncatable

theorem intersect_comm (a b : Recoverability3) : intersect a b = intersect b a := by
  cases a <;> cases b <;> rfl

theorem intersect_assoc (a b c : Recoverability3) :
    intersect (intersect a b) c = intersect a (intersect b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem intersect_idem (a : Recoverability3) : intersect a a = a := by
  cases a <;> rfl

theorem intersect_top_left (a : Recoverability3) : intersect .truncatable a = a := by
  cases a <;> rfl

theorem intersect_top_right (a : Recoverability3) : intersect a .truncatable = a := by
  cases a <;> rfl

theorem intersect_bot_left (a : Recoverability3) : intersect .none a = .none := by
  cases a <;> rfl

theorem intersect_bot_right (a : Recoverability3) : intersect a .none = .none := by
  cases a <;> rfl

end Recoverability3

/-- Full `StateRecoverability` from `crates/siphon/src/state_contract.rs:81-91`,
    normalized so `ClosedBlock 0` is forbidden (represented as `SnapshotOnly`) and
    `ClosedBlock 1` is `Truncatable` (canonical normal form). -/
inductive StateRecoverability where
  | truncatable
  | closedBlock (b : Nat) (hb : 1 < b)
  | snapshotOnly
deriving DecidableEq

namespace StateRecoverability

/-- Exact meet (`R_a ∩ R_b`) matching `state_contract.rs:116-129` (using exact `Nat.lcm`). -/
def intersect : StateRecoverability → StateRecoverability → StateRecoverability
  | .snapshotOnly, _ => .snapshotOnly
  | _, .snapshotOnly => .snapshotOnly
  | .truncatable, x => x
  | x, .truncatable => x
  | .closedBlock a ha, .closedBlock b hb =>
    .closedBlock (Nat.lcm a b) (by
      have ha_pos : 0 < a := by omega
      have hb_pos : 0 < b := by omega
      have hdiv : a ∣ Nat.lcm a b := Nat.dvd_lcm_left a b
      have hlcm_pos : 0 < Nat.lcm a b := by
        unfold Nat.lcm
        have hgcd_pos : 0 < Nat.gcd a b := Nat.gcd_pos_of_pos_left b ha_pos
        have hgcd_le : Nat.gcd a b ≤ a := Nat.gcd_le_left b ha_pos
        have hmul : Nat.gcd a b ≤ a * b := Nat.le_trans hgcd_le (Nat.le_mul_of_pos_right a hb_pos)
        exact Nat.div_pos hmul hgcd_pos
      have hle : a ≤ Nat.lcm a b := Nat.le_of_dvd hlcm_pos hdiv
      omega)

theorem intersect_comm (a b : StateRecoverability) : intersect a b = intersect b a := by
  cases a <;> cases b <;> simp [intersect, Nat.lcm_comm]

theorem intersect_assoc (a b c : StateRecoverability) :
    intersect (intersect a b) c = intersect a (intersect b c) := by
  cases a <;> cases b <;> cases c <;> simp [intersect, Nat.lcm_assoc]

theorem intersect_idem (a : StateRecoverability) : intersect a a = a := by
  cases a <;> simp [intersect, Nat.lcm_self]

theorem intersect_top_left (a : StateRecoverability) : intersect .truncatable a = a := by
  cases a <;> rfl

theorem intersect_top_right (a : StateRecoverability) : intersect a .truncatable = a := by
  cases a <;> rfl

theorem intersect_bot_left (a : StateRecoverability) : intersect .snapshotOnly a = .snapshotOnly := by
  cases a <;> rfl

theorem intersect_bot_right (a : StateRecoverability) : intersect a .snapshotOnly = .snapshotOnly := by
  cases a <;> rfl

/-- Exact Qwen 4 MoE recoverability (`prefix_cache.rs:119-120`):
    `QSA KV (Truncatable) ∩ GDN/PLE recurrent (SnapshotOnly) = SnapshotOnly`. -/
theorem qwen4_recoverability_eq :
    intersect .truncatable .snapshotOnly = .snapshotOnly := rfl

end StateRecoverability

/-! ## 2. Append-Only KV Cache & Live-Slot KV-Skip Observational Equivalence -/

section LiveKvSkip

variable {Token KVEntry RecState : Type}

/-- Abstract model of a Qwen 4 active slot (`model.rs:13976-14029`):
    - `kvPages`: append-only Full-Attention / MTP KV cache indexed by position `Nat`,
    - `pos`: current sequence cursor,
    - `ropeDelta`: RoPE position offset,
    - `liveKey`: exact token prefix currently resident in `kvPages[0..pos)`,
    - `recurrent`: non-rewindable recurrent/conv state (GDN `S`, PLE/GDN conv rings). -/
structure SlotState (Token KVEntry RecState : Type) where
  kvPages : Nat → Option KVEntry
  pos : Nat
  ropeDelta : Int
  liveKey : List Token
  recurrent : RecState

/-- Captured prefix cache snapshot at cursor `snapPos`. -/
structure Snapshot (Token KVEntry RecState : Type) where
  key : List Token
  pos : Nat
  ropeDelta : Int
  kvPages : Nat → Option KVEntry
  recurrent : RecState

/-- Empty slot initialized with a given `ropeDelta` and initial recurrent state `rec0`. -/
def SlotState.empty (ropeDelta : Int) (rec0 : RecState) : SlotState Token KVEntry RecState :=
  ⟨fun _ => none, 0, ropeDelta, [], rec0⟩

/-- One strictly append-only KV + recurrent decode/prefill step:
    - Writes `kvPages` ONLY at index `st.pos`,
    - Leaves every other index `p ≠ st.pos` untouched,
    - Advances `pos` by 1 and appends `tok` to `liveKey`. -/
def stepSlot
    (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tok : Token) :
    SlotState Token KVEntry RecState :=
  let nextKey := st.liveKey ++ [tok]
  { kvPages := fun p => if p = st.pos then some (mkKV st.pos nextKey st.ropeDelta) else st.kvPages p
    pos := st.pos + 1
    ropeDelta := st.ropeDelta
    liveKey := nextKey
    recurrent := stepRec st.recurrent tok }

/-- Run `stepSlot` across a sequence of tokens. -/
def runSlot
    (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (toks : List Token) :
    SlotState Token KVEntry RecState :=
  toks.foldl (stepSlot mkKV stepRec) st

theorem runSlot_nil (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) :
    runSlot mkKV stepRec st [] = st := rfl

theorem runSlot_cons (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tok : Token) (rest : List Token) :
    runSlot mkKV stepRec st (tok :: rest) =
    runSlot mkKV stepRec (stepSlot mkKV stepRec st tok) rest := rfl

theorem stepSlot_pos (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tok : Token) :
    (stepSlot mkKV stepRec st tok).pos = st.pos + 1 := rfl

theorem stepSlot_ropeDelta (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tok : Token) :
    (stepSlot mkKV stepRec st tok).ropeDelta = st.ropeDelta := rfl

theorem stepSlot_liveKey (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tok : Token) :
    (stepSlot mkKV stepRec st tok).liveKey = st.liveKey ++ [tok] := rfl

theorem runSlot_append (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (xs ys : List Token) :
    runSlot mkKV stepRec st (xs ++ ys) =
    runSlot mkKV stepRec (runSlot mkKV stepRec st xs) ys := by
  unfold runSlot
  exact List.foldl_append

/-- Cursor and metadata invariants of `runSlot`. -/
theorem runSlot_meta (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (toks : List Token) :
    (runSlot mkKV stepRec st toks).pos = st.pos + toks.length ∧
    (runSlot mkKV stepRec st toks).ropeDelta = st.ropeDelta ∧
    (runSlot mkKV stepRec st toks).liveKey = st.liveKey ++ toks := by
  induction toks generalizing st with
  | nil => simp [runSlot]
  | cons tok rest ih =>
    rw [runSlot_cons]
    have ⟨hpos, hrope, hkey⟩ := ih (stepSlot mkKV stepRec st tok)
    rw [stepSlot_pos] at hpos
    rw [stepSlot_ropeDelta] at hrope
    rw [stepSlot_liveKey] at hkey
    simp only [List.length_cons, List.append_assoc, List.singleton_append] at *
    exact ⟨by omega, hrope, hkey⟩

/-- **Strict Append-Only KV Preservation:**
    Advancing a slot by ANY token suffix `tail` NEVER modifies any KV page at index `p < st.pos`! -/
theorem append_only_preserves_prefix
    (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (st : SlotState Token KVEntry RecState) (tail : List Token)
    {p : Nat} (hp : p < st.pos) :
    (runSlot mkKV stepRec st tail).kvPages p = st.kvPages p := by
  induction tail generalizing st with
  | nil => rfl
  | cons tok rest ih =>
    rw [runSlot_cons]
    have hp' : p < (stepSlot mkKV stepRec st tok).pos := by
      rw [stepSlot_pos]; omega
    rw [ih (stepSlot mkKV stepRec st tok) hp']
    unfold stepSlot
    dsimp only
    have hne : p ≠ st.pos := by omega
    simp [hne]

/-- Capture a snapshot from the current slot state. -/
def captureSnapshot (st : SlotState Token KVEntry RecState) :
    Snapshot Token KVEntry RecState :=
  ⟨st.liveKey, st.pos, st.ropeDelta, st.kvPages, st.recurrent⟩

/-- Full snapshot restore: copies BOTH `kvPages` and `recurrent` from `snap`. -/
def fullRestore (snap : Snapshot Token KVEntry RecState) :
    SlotState Token KVEntry RecState :=
  { kvPages := fun p => if p < snap.pos then snap.kvPages p else none
    pos := snap.pos
    ropeDelta := snap.ropeDelta
    liveKey := snap.key
    recurrent := snap.recurrent }

/-- Guard condition `kv_live` from `model.rs:13976-13978`:
    live slot has at least `snap.pos` tokens, matching `ropeDelta`, and matching prefix `key[..snap.pos]`. -/
def kvLiveGuard [DecidableEq Token] (live : SlotState Token KVEntry RecState)
    (snap : Snapshot Token KVEntry RecState) : Prop :=
  snap.pos ≤ live.liveKey.length ∧
  live.ropeDelta = snap.ropeDelta ∧
  live.liveKey.take snap.pos = snap.key.take snap.pos

/-- Fast live-slot restore (`model.rs:13987-14009`):
    when `kv_live` holds, SKIPS copying `kvPages[0..snap.pos)` completely and restores ONLY
    `recurrent`, `pos`, `ropeDelta`, and `liveKey` metadata! -/
def fastLiveKvRestore (live : SlotState Token KVEntry RecState)
    (snap : Snapshot Token KVEntry RecState) :
    SlotState Token KVEntry RecState :=
  { kvPages := live.kvPages
    pos := snap.pos
    ropeDelta := snap.ropeDelta
    liveKey := snap.key
    recurrent := snap.recurrent }

/-- Observational indistinguishability up to cursor `bound`:
    identical cursor, RoPE delta, token key, recurrent state, and identical KV pages
    for EVERY attention query position `p < bound`. -/
def ObsEqUpTo (bound : Nat) (s1 s2 : SlotState Token KVEntry RecState) : Prop :=
  s1.pos = s2.pos ∧
  s1.ropeDelta = s2.ropeDelta ∧
  s1.liveKey = s2.liveKey ∧
  s1.recurrent = s2.recurrent ∧
  ∀ p, p < bound → s1.kvPages p = s2.kvPages p

/-- **Main Theorem — Live-Slot KV-Skip Soundness (`model.rs:13976-14002`):**
    Suppose `snap` was captured after running `prefixToks` from an empty slot `(ropeDelta, rec0)`,
    and `live` was obtained by running `liveToks` from `(ropeDelta, rec0)` with
    `liveToks.take prefixToks.length = prefixToks` and `prefixToks.length ≤ liveToks.length`
    (i.e. `kvLiveGuard` holds!).
    Then `fastLiveKvRestore live snap` (which skips copying all Full-Attention & MTP KV pages)
    is **observationally indistinguishable for all queries at positions `< snap.pos`** from
    `fullRestore snap`! -/
theorem live_kv_skip_obs_equiv [DecidableEq Token]
    (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (ropeDelta : Int) (rec0 : RecState)
    (prefixToks liveToks : List Token)
    (hpref_len : prefixToks.length ≤ liveToks.length)
    (hpref_eq : liveToks.take prefixToks.length = prefixToks) :
    let stSnap := runSlot mkKV stepRec (SlotState.empty ropeDelta rec0) prefixToks
    let snap := captureSnapshot stSnap
    let live := runSlot mkKV stepRec (SlotState.empty ropeDelta rec0) liveToks
    kvLiveGuard live snap ∧
    ObsEqUpTo snap.pos (fastLiveKvRestore live snap) (fullRestore snap) := by
  dsimp only
  have hsplit : liveToks = prefixToks ++ liveToks.drop prefixToks.length := by
    have h := List.take_append_drop prefixToks.length liveToks
    rw [hpref_eq] at h
    exact h.symm
  have hmeta_snap := runSlot_meta mkKV stepRec (SlotState.empty ropeDelta rec0) prefixToks
  have hmeta_live := runSlot_meta mkKV stepRec (SlotState.empty ropeDelta rec0) liveToks
  simp only [SlotState.empty, Nat.zero_add, List.nil_append] at hmeta_snap hmeta_live
  constructor
  · unfold kvLiveGuard captureSnapshot SlotState.empty
    dsimp only
    rw [hmeta_snap.1, hmeta_snap.2.1, hmeta_snap.2.2, hmeta_live.2.1, hmeta_live.2.2]
    exact ⟨hpref_len, rfl, by rw [hpref_eq, List.take_length]⟩
  · unfold ObsEqUpTo fastLiveKvRestore fullRestore captureSnapshot
    refine ⟨rfl, rfl, rfl, rfl, ?_⟩
    intro p hp
    simp only [hp, ↓reduceIte]
    rw [hsplit, runSlot_append]
    exact append_only_preserves_prefix mkKV stepRec _ (liveToks.drop prefixToks.length) hp

/-- **Future-Execution Preservation:**
    Because future steps overwrite `kvPages` at `pos, pos + 1, ...` before reading them,
    if two slots are observationally indistinguishable up to `s1.pos = s2.pos`, then
    running ANY future token suffix `future` preserves full observational indistinguishability
    across the entire extended context `0 .. pos + future.length`! -/
theorem obs_equiv_preserved_by_future_steps
    (mkKV : Nat → List Token → Int → KVEntry)
    (stepRec : RecState → Token → RecState)
    (s1 s2 : SlotState Token KVEntry RecState)
    (hobs : ObsEqUpTo s1.pos s1 s2)
    (future : List Token) :
    ObsEqUpTo (s1.pos + future.length)
      (runSlot mkKV stepRec s1 future)
      (runSlot mkKV stepRec s2 future) := by
  induction future generalizing s1 s2 with
  | nil =>
    simpa [runSlot] using hobs
  | cons tok rest ih =>
    obtain ⟨hpos, hrope, hkey, hrec, hkv⟩ := hobs
    have hstep : ObsEqUpTo (stepSlot mkKV stepRec s1 tok).pos
        (stepSlot mkKV stepRec s1 tok) (stepSlot mkKV stepRec s2 tok) := by
      unfold ObsEqUpTo stepSlot
      dsimp only
      refine ⟨by omega, hrope, by rw [hkey], by rw [hrec], ?_⟩
      intro p hp
      by_cases hpeq : p = s1.pos
      · have hpeq2 : p = s2.pos := by omega
        simp [hpeq, hpeq2, hpos, hkey, hrope]
      · have hpeq2 : p ≠ s2.pos := by omega
        have hplt : p < s1.pos := by omega
        simp [hpeq, hpeq2, hkv p hplt]
    have hnext := ih (stepSlot mkKV stepRec s1 tok) (stepSlot mkKV stepRec s2 tok) hstep
    rw [runSlot_cons, runSlot_cons]
    have hlen : (stepSlot mkKV stepRec s1 tok).pos + rest.length = s1.pos + (tok :: rest).length := by
      rw [stepSlot_pos]; simp; omega
    rwa [hlen] at hnext

end LiveKvSkip

end Siphon.PrefixCache
