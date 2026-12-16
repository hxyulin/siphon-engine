/-
  Audit.lean
  Run `lake env lean Audit.lean` to inspect the exact Lean axioms used by every main theorem.
  Only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) — or zero axioms —
  are permitted; `sorryAx`, `Lean.ofReduceBool`, and custom axioms are strictly forbidden.
-/

import Proofs

-- 1. Proofs.Race
#print axioms Siphon.Race.unmix64_mix64
#print axioms Siphon.Race.mix64_unmix64
#print axioms Siphon.Race.mix64_bijective
#print axioms Siphon.Race.mix64_ref_vec1
#print axioms Siphon.Race.mix64_ref_vec2
#print axioms Siphon.Race.mix64_ref_vec3
#print axioms Siphon.Race.drawKey_injective_pos
#print axioms Siphon.Race.drawKey_injective_seed
#print axioms Siphon.Race.tokenHash_injective_tok
#print axioms Siphon.Race.salts_pairwise_distinct
#print axioms Siphon.Race.salt_domain_separation
#print axioms Siphon.Race.raceMax_comm
#print axioms Siphon.Race.raceMax_assoc
#print axioms Siphon.Race.raceReduce_append
#print axioms Siphon.Race.coupled_spec_lossless
#print axioms Siphon.Race.coupled_spec_exact_marginal
#print axioms Siphon.Race.beta_output_isDist
#print axioms Siphon.Race.beta_one_exact
#print axioms Siphon.Race.beta_zero_out_of_support
#print axioms Siphon.Race.beta_l1_bound
#print axioms Siphon.Race.beta_tv_cor

-- 2. Proofs.SampleFilter
#print axioms Siphon.SampleFilter.limb_sum_no_overflow
#print axioms Siphon.SampleFilter.Limb3.encode_value
#print axioms Siphon.SampleFilter.Limb3.add_assoc
#print axioms Siphon.SampleFilter.Limb3.add_comm
#print axioms Siphon.SampleFilter.Limb3.sumList_limbs_fit_u32
#print axioms Siphon.SampleFilter.Limb3.limb3U32_getU64_exact
#print axioms Siphon.SampleFilter.Limb3.cluster_merge_bit_identical
#print axioms Siphon.SampleFilter.topK_keeps_argmax
#print axioms Siphon.SampleFilter.topP_keeps_argmax
#print axioms Siphon.SampleFilter.minP_keeps_argmax
#print axioms Siphon.SampleFilter.topK_preserves_ties
#print axioms Siphon.SampleFilter.topP_preserves_ties
#print axioms Siphon.SampleFilter.minP_preserves_ties
#print axioms Siphon.SampleFilter.pipeline_invariants

-- 3. Proofs.OnlineSoftmax
#print axioms Siphon.OnlineSoftmax.TileState.merge_comm
#print axioms Siphon.OnlineSoftmax.TileState.merge_assoc
#print axioms Siphon.OnlineSoftmax.TileState.evalSeq_append
#print axioms Siphon.OnlineSoftmax.TileState.evalSeq_flatten
#print axioms Siphon.OnlineSoftmax.TileState.refAttn_shift_invariant
#print axioms Siphon.OnlineSoftmax.TileState.flash_attention_split_exact
#print axioms Siphon.OnlineSoftmax.TileState.flash_attention_partition_exact

-- 4. Proofs.GdnChunk
#print axioms Siphon.GdnChunk.wyChunk_extend_apply
#print axioms Siphon.GdnChunk.gdn_chunk_wy_eq_seq
#print axioms Siphon.GdnChunk.gdn_multichunk_eq_seq
#print axioms Siphon.GdnChunk.gdn_tree_branch_equivalence

-- 5. Proofs.PrefixCache
#print axioms Siphon.PrefixCache.Recoverability3.intersect_comm
#print axioms Siphon.PrefixCache.Recoverability3.intersect_assoc
#print axioms Siphon.PrefixCache.Recoverability3.intersect_idem
#print axioms Siphon.PrefixCache.StateRecoverability.intersect_comm
#print axioms Siphon.PrefixCache.StateRecoverability.intersect_assoc
#print axioms Siphon.PrefixCache.StateRecoverability.intersect_idem
#print axioms Siphon.PrefixCache.StateRecoverability.qwen4_recoverability_eq
#print axioms Siphon.PrefixCache.append_only_preserves_prefix
#print axioms Siphon.PrefixCache.live_kv_skip_obs_equiv
#print axioms Siphon.PrefixCache.obs_equiv_preserved_by_future_steps

-- 6. Proofs.QuantPack
#print axioms Siphon.QuantPack.unpack_pack
#print axioms Siphon.QuantPack.pack_unpack
#print axioms Siphon.QuantPack.e2m1_sign_symmetry
#print axioms Siphon.QuantPack.e2m1_zeros
#print axioms Siphon.QuantPack.e2m1_zero_iff
#print axioms Siphon.QuantPack.e2m1_pos_strict_mono
#print axioms Siphon.QuantPack.e2m1_sm89_prmt_exact
#print axioms Siphon.QuantPack.int4_signExtend_8_exact
#print axioms Siphon.QuantPack.int4_signExtend_32_exact
#print axioms Siphon.QuantPack.int4_range
#print axioms Siphon.QuantPack.hint4_repack_roundtrip
#print axioms Siphon.QuantPack.hint4_unpack_roundtrip
#print axioms Siphon.QuantPack.dual_scale_dot_exact
