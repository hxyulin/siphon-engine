/-
  Proofs/QuantPack.lean
  Bit-level quantization packing/unpacking, OCP FP4 E2M1 table & Ada `sm_89`
  `prmt.b32` hardware decoder equivalence, signed INT4 sign extension,
  HINT4XL paired codeword repacking, and dual-scale dequantization identities.

  Shared across Siphon and Laminar. Grounded in:
    - crates/siphon-cuda/src/ops/include/arch.cuh (lines 38-43)
    - laminar/crates/laminar-core/src/dsl/lower_cuda.rs (lines 1198-1217)
    - laminar/crates/laminar-core/src/dsl/hint4_cuda_prelude.cuh (lines 2335-2353)
-/

import Proofs.Algebra

namespace Siphon.QuantPack

open Siphon.Algebra
open Siphon.Algebra.CommRing

/-! ## 1. `BitVec 8 ↔ (BitVec 4, BitVec 4)` Nibble Packing Bijection -/

/-- Pack two 4-bit nibbles (low nibble in bits 0..3, high nibble in bits 4..7) into one byte. -/
def packNibble (lo hi : BitVec 4) : BitVec 8 :=
  lo.zeroExtend 8 ||| (hi.zeroExtend 8 <<< 4)

/-- Unpack one byte into `(lo, hi)` 4-bit nibbles. -/
def unpackNibble (b : BitVec 8) : BitVec 4 × BitVec 4 :=
  (b.truncate 4, (b >>> 4).truncate 4)

theorem unpack_pack (lo hi : BitVec 4) : unpackNibble (packNibble lo hi) = (lo, hi) := by
  revert lo hi
  decide

theorem pack_unpack (b : BitVec 8) :
    packNibble (unpackNibble b).1 (unpackNibble b).2 = b := by
  revert b
  decide

/-! ## 2. OCP FP4 E2M1 Table (Exact Half-Integer Representation) -/

/-- Exact OCP FP4 E2M1 value multiplied by 2 (so every code is an exact integer:
    `0, 0.5, 1, 1.5, 2, 3, 4, 6` → `0, 1, 2, 3, 4, 6, 8, 12`, with sign bit 3). -/
def e2m1MagDouble (mag : BitVec 3) : Int :=
  match mag.toNat with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

def e2m1Double (n : BitVec 4) : Int :=
  let mag := e2m1MagDouble (n.truncate 3)
  if n.getLsbD 3 then -mag else mag

/-- Sign symmetry: flipping bit 3 (`n ^^^ 0x8`) negates the decoded value for all 16 codes. -/
theorem e2m1_sign_symmetry (n : BitVec 4) : e2m1Double (n ^^^ 8#4) = - e2m1Double n := by
  revert n
  decide

/-- Exact zero representations: `0x0` (+0.0) and `0x8` (-0.0) decode to 0, and no other code does. -/
theorem e2m1_zeros : e2m1Double 0#4 = 0 ∧ e2m1Double 8#4 = 0 := by
  decide

theorem e2m1_zero_iff (n : BitVec 4) : e2m1Double n = 0 ↔ n = 0#4 ∨ n = 8#4 := by
  revert n
  decide

/-- Strict monotonicity on the 8 nonnegative E2M1 codes `0..7`. -/
theorem e2m1_pos_strict_mono (a b : BitVec 4) (hab : a.toNat < b.toNat) (hb : b.toNat < 8) :
    e2m1Double a < e2m1Double b := by
  revert a b
  decide

/-! ## 3. Exact Ada (`sm_89`) `prmt.b32` E2M1x2 → IEEE-754 F16x2 Hardware Decoder -/

/-- IEEE-754 binary16 (FP16) exact bit pattern for each 4-bit OCP E2M1 code. -/
def e2m1ToF16Spec (n : BitVec 4) : BitVec 16 :=
  let sign : BitVec 16 := if n.getLsbD 3 then 0x8000#16 else 0x0000#16
  let mag : BitVec 16 :=
    match (n.truncate 3).toNat with
    | 0 => 0x0000#16 -- 0.0
    | 1 => 0x3800#16 -- 0.5
    | 2 => 0x3c00#16 -- 1.0
    | 3 => 0x3e00#16 -- 1.5
    | 4 => 0x4000#16 -- 2.0
    | 5 => 0x4200#16 -- 3.0
    | 6 => 0x4400#16 -- 4.0
    | _ => 0x4600#16 -- 6.0
  sign ||| mag

/-- Exact PTX `prmt.b32` (default mode) byte-selection semantics. -/
def prmtB32 (a b sel : BitVec 32) : BitVec 32 :=
  let pickByte (idx : Nat) : BitVec 8 :=
    let k := idx % 8
    if k < 4 then
      ((a >>> (8 * k)).truncate 8)
    else
      ((b >>> (8 * (k - 4))).truncate 8)
  let b0 := pickByte (sel.toNat % 16)
  let b1 := pickByte ((sel.toNat / 16) % 16)
  let b2 := pickByte ((sel.toNat / 256) % 16)
  let b3 := pickByte ((sel.toNat / 4096) % 16)
  b0.zeroExtend 32 ||| (b1.zeroExtend 32 <<< 8) |||
    (b2.zeroExtend 32 <<< 16) ||| (b3.zeroExtend 32 <<< 24)

/-- Exact Ada `e2m1x2_to_f16x2_sm89` from `arch.cuh:38-43` and `lower_cuda.rs:1199-1204`. -/
def e2m1x2ToF16x2Sm89 (byte : BitVec 8) : BitVec 32 :=
  let b32 := byte.zeroExtend 32
  let sel := ((b32 &&& 0x7#32) <<< 4) ||| ((b32 &&& 0x70#32) <<< 8)
  let h := prmtB32 0x3e3c3800#32 0x46444240#32 sel
  h ||| ((b32 &&& 0x8#32) <<< 12) ||| ((b32 &&& 0x80#32) <<< 24)

/-- **Hardware Decoder Equivalence (All 256 Byte Pairs):**
    `e2m1x2_to_f16x2_sm89` produces the exact IEEE-754 F16x2 bit pattern of
    `(e2m1ToF16Spec lo, e2m1ToF16Spec hi)` for EVERY possible byte `0x00..0xff`! -/
theorem e2m1_sm89_prmt_exact (byte : BitVec 8) :
    let (lo, hi) := unpackNibble byte
    e2m1x2ToF16x2Sm89 byte =
      (e2m1ToF16Spec lo).zeroExtend 32 ||| ((e2m1ToF16Spec hi).zeroExtend 32 <<< 16) := by
  revert byte
  decide

/-! ## 4. Signed INT4 Sign Extension & HINT4XL Paired Repacking -/

/-- Exact signed INT4 two's-complement sign extension to INT8 preserves value. -/
theorem int4_signExtend_8_exact (n : BitVec 4) : (n.signExtend 8).toInt = n.toInt := by
  revert n
  decide

/-- Exact signed INT4 two's-complement sign extension to INT32 preserves value. -/
theorem int4_signExtend_32_exact (n : BitVec 4) : (n.signExtend 32).toInt = n.toInt := by
  revert n
  decide

/-- Exact signed INT4 value range `[-8, 7]`. -/
theorem int4_range (n : BitVec 4) : -8 ≤ n.toInt ∧ n.toInt ≤ 7 := by
  revert n
  decide

/-- Exact `hint4_repack_codes_paired_impl` permutation (`hint4_cuda_prelude.cuh:2347-2351`):
    interleaves 8 `uint16_t` codewords `[s0, s1, s2, s3, s4, s5, s6, s7]` into
    `[s0, s4, s1, s5, s2, s6, s3, s7]`. -/
def hint4RepackIdx (i : Fin 8) : Fin 8 :=
  if h : i.val % 2 = 0 then
    ⟨i.val / 2, by omega⟩
  else
    ⟨4 + i.val / 2, by omega⟩

def hint4UnpackIdx (j : Fin 8) : Fin 8 :=
  if h : j.val < 4 then
    ⟨2 * j.val, by omega⟩
  else
    ⟨2 * (j.val - 4) + 1, by omega⟩

theorem hint4_repack_unpack_inv (i : Fin 8) : hint4UnpackIdx (hint4RepackIdx i) = i := by
  revert i
  decide

theorem hint4_unpack_repack_inv (j : Fin 8) : hint4RepackIdx (hint4UnpackIdx j) = j := by
  revert j
  decide

/-- Repacking an 8-element `u16` block (`16 B`) is an exact lossless bijection. -/
def hint4RepackBlock {α : Type} (s : Fin 8 → α) : Fin 8 → α :=
  fun i => s (hint4RepackIdx i)

def hint4UnpackBlock {α : Type} (d : Fin 8 → α) : Fin 8 → α :=
  fun j => d (hint4UnpackIdx j)

theorem hint4_repack_roundtrip {α : Type} (s : Fin 8 → α) :
    hint4UnpackBlock (hint4RepackBlock s) = s := by
  funext j
  unfold hint4UnpackBlock hint4RepackBlock
  rw [hint4_unpack_repack_inv]

theorem hint4_unpack_roundtrip {α : Type} (d : Fin 8 → α) :
    hint4RepackBlock (hint4UnpackBlock d) = d := by
  funext i
  unfold hint4RepackBlock hint4UnpackBlock
  rw [hint4_repack_unpack_inv]

/-! ## 5. Dual-Scale Block-Quantized Dequantization Identity -/

/-- **Dual-Scale Block-Quantized Dot Product Exactness:**
    In any `CommRing` (abstracting exact arithmetic of block-scaled NVFP4 / MXFP8 / HINT4XL
    GEMM), factoring per-group weight scale `sw g` and activation scale `sx g` outside the
    inner integer/FP4 dot product is algebraically identical to dequantizing every element first:
    `∑_g (sw g * sx g) * (∑_i w g i * x g i) = ∑_g ∑_i (sw g * w g i) * (sx g * x g i)`. -/
theorem dual_scale_dot_exact {R : Type u} [CommRing R] {G B : Nat}
    (sw sx : Fin G → R) (w x : Fin G → Fin B → R) :
    finSum (fun g => CommRing.mul (CommRing.mul (sw g) (sx g))
      (finSum (fun i => CommRing.mul (w g i) (x g i)))) =
    finSum (fun g => finSum (fun i =>
      CommRing.mul (CommRing.mul (sw g) (w g i)) (CommRing.mul (sx g) (x g i)))) := by
  apply finSum_congr
  intro g
  rw [← finSum_mul_left]
  apply finSum_congr
  intro i
  rw [CommRing.mul_assoc, CommRing.mul_assoc]
  congr 1
  rw [← CommRing.mul_assoc (sx g), CommRing.mul_comm (sx g) (w g i), CommRing.mul_assoc]

end Siphon.QuantPack
