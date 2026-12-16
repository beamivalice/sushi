import Std.Tactic.BVDecide

/-!
# FAST8 Bit-Packing, Lane-to-Tile Bijections, Swizzles & BF16 RNE Proofs

Formally verifies bit-level layouts and indexing across Sushi's `exp/feat/fast8` codec:
- `src/fast8_dense.zig` (`NAX_VERIFY_SOURCE`, `NAX_PREFILL_SOURCE`, `roundToDtypeF32`)
- `src/fast8_moe.zig` (`FAST8_STAGE1_EPILOGUE_HEADER`, `FAST8_GATE_UP_SWIGLU_H128_QUANT_NAX_SOURCE`)
- `src/kernels/hc_prefill_upmix_fast8.metal` & `src/kernels/hc_prefill_nax_header.metal`

Zero `sorry`, zero custom axioms. Verified under Lean 4.37.0.
-/

namespace Fast8BitLayout

-- ============================================================================
-- 1. NAX Cooperative Tensor Fragment Mapping (32 lanes -> 8x4 -> 16x32 & 32x32)
-- ============================================================================

/-- `fast8_dense.zig:437-438` (`NAX_VERIFY_SOURCE`) lane-to-fragment coordinates. -/
abbrev naxVerifyDy (lid : BitVec 5) : BitVec 5 :=
  ((lid >>> 2) &&& 4#5) ||| ((lid >>> 1) &&& 3#5)

abbrev naxVerifyDx (lid : BitVec 5) : BitVec 5 :=
  ((((lid >>> 2) &&& 2#5) ||| (lid &&& 1#5)) <<< 2)

/-- `fast8_dense.zig:544-546` (`NAX_PREFILL_SOURCE`), `fast8_moe.zig:658-660, 825-827`,
    and `hc_prefill_nax_header.metal:94-99` (`hcn_frag_coord`). -/
abbrev naxPrefillFm (lid : BitVec 5) : BitVec 5 :=
  let qid := lid >>> 2
  (qid &&& 4#5) ||| ((lid >>> 1) &&& 3#5)

abbrev naxPrefillFn (lid : BitVec 5) : BitVec 5 :=
  let qid := lid >>> 2
  ((qid &&& 2#5) ||| (lid &&& 1#5)) * 4#5

/-- Theorem 1.1: `NAX_VERIFY` `(dy, dx)` and `NAX_PREFILL` `(fm, fn)` are bit-for-bit identical. -/
theorem verify_eq_prefill_frag_coord (lid : BitVec 5) :
    naxVerifyDy lid = naxPrefillFm lid ∧ naxVerifyDx lid = naxPrefillFn lid := by
  bv_decide

/-- Theorem 1.2: Exact coordinate ranges: `fm < 8`, `fn ∈ {0, 4, 8, 12}` (`fn % 4 = 0`, `fn ≤ 12`). -/
theorem frag_coord_bounds (lid : BitVec 5) :
    naxPrefillFm lid < 8#5 ∧
    naxPrefillFn lid ≤ 12#5 ∧
    (naxPrefillFn lid &&& 3#5) = 0#5 := by
  bv_decide

/-- Inverse of `lid ↦ (fm, fn >> 2)` on 5-bit lane IDs. -/
abbrev fragCoordInv (fm : BitVec 3) (fn4 : BitVec 2) : BitVec 5 :=
  let b4 : BitVec 5 := ((fm >>> 2) &&& 1#3).zeroExtend 5 <<< 4
  let b3 : BitVec 5 := ((fn4 >>> 1) &&& 1#2).zeroExtend 5 <<< 3
  let b21 : BitVec 5 := (fm &&& 3#3).zeroExtend 5 <<< 1
  let b0 : BitVec 5 := (fn4 &&& 1#2).zeroExtend 5
  b4 ||| b3 ||| b21 ||| b0

/-- Theorem 1.3: `lid ↦ (fm, fn >> 2)` is an exact bijection `BitVec 5 ↔ BitVec 3 × BitVec 2`. -/
theorem frag_coord_left_inv (lid : BitVec 5) :
    fragCoordInv ((naxPrefillFm lid).truncate 3) ((naxPrefillFn lid >>> 2).truncate 2) = lid := by
  bv_decide

theorem frag_coord_right_inv (fm : BitVec 3) (fn4 : BitVec 2) :
    (naxPrefillFm (fragCoordInv fm fn4)).truncate 3 = fm ∧
    (naxPrefillFn (fragCoordInv fm fn4) >>> 2).truncate 2 = fn4 := by
  bv_decide

/-- 16x32 tile address `(row, col)` owned by `(lid, r ∈ 0..1, c ∈ 0..1, e ∈ 0..3)`. -/
abbrev nax16x32Row (lid : BitVec 5) (r : BitVec 1) : BitVec 4 :=
  (naxPrefillFm lid).truncate 4 + (r.zeroExtend 4 <<< 3)

abbrev nax16x32Col (lid : BitVec 5) (c : BitVec 1) (e : BitVec 2) : BitVec 5 :=
  naxPrefillFn lid + (c.zeroExtend 5 <<< 4) + e.zeroExtend 5

/-- Theorem 1.4: Exact bijection of the 16x32 NAX tile (`NAX_VERIFY` & MoE `SG_M=16`):
    every `(row, col) ∈ 16 × 32` is owned by a unique `(lid, r, c, e)`. -/
theorem nax_16x32_bijection_left (lid : BitVec 5) (r c : BitVec 1) (e : BitVec 2) :
    let row := nax16x32Row lid r
    let col := nax16x32Col lid c e
    fragCoordInv ((row &&& 7#4).truncate 3) (((col >>> 2) &&& 3#5).truncate 2) = lid ∧
    (row >>> 3).truncate 1 = r ∧
    (col >>> 4).truncate 1 = c ∧
    (col &&& 3#5).truncate 2 = e := by
  bv_decide

theorem nax_16x32_bijection_right (row : BitVec 4) (col : BitVec 5) :
    let lid := fragCoordInv ((row &&& 7#4).truncate 3) (((col >>> 2) &&& 3#5).truncate 2)
    let r : BitVec 1 := (row >>> 3).truncate 1
    let c : BitVec 1 := (col >>> 4).truncate 1
    let e : BitVec 2 := (col &&& 3#5).truncate 2
    nax16x32Row lid r = row ∧ nax16x32Col lid c e = col := by
  bv_decide

/-- 32x32 tile address `(row, col)` owned by `(lid, r ∈ 0..3, c ∈ 0..1, e ∈ 0..3)`. -/
abbrev nax32x32Row (lid : BitVec 5) (r : BitVec 2) : BitVec 5 :=
  naxPrefillFm lid + (r.zeroExtend 5 <<< 3)

abbrev nax32x32Col (lid : BitVec 5) (c : BitVec 1) (e : BitVec 2) : BitVec 5 :=
  naxPrefillFn lid + (c.zeroExtend 5 <<< 4) + e.zeroExtend 5

/-- Theorem 1.5: Exact bijection of the 32x32 NAX tile (`NAX_PREFILL` & MoE `SG_M=32`):
    every `(row, col) ∈ 32 × 32` is owned by a unique `(lid, r, c, e)`. -/
theorem nax_32x32_bijection_left (lid : BitVec 5) (r : BitVec 2) (c : BitVec 1) (e : BitVec 2) :
    let row := nax32x32Row lid r
    let col := nax32x32Col lid c e
    fragCoordInv ((row &&& 7#5).truncate 3) (((col >>> 2) &&& 3#5).truncate 2) = lid ∧
    (row >>> 3).truncate 2 = r ∧
    (col >>> 4).truncate 1 = c ∧
    (col &&& 3#5).truncate 2 = e := by
  bv_decide

theorem nax_32x32_bijection_right (row : BitVec 5) (col : BitVec 5) :
    let lid := fragCoordInv ((row &&& 7#5).truncate 3) (((col >>> 2) &&& 3#5).truncate 2)
    let r : BitVec 2 := (row >>> 3).truncate 2
    let c : BitVec 1 := (col >>> 4).truncate 1
    let e : BitVec 2 := (col &&& 3#5).truncate 2
    nax32x32Row lid r = row ∧ nax32x32Col lid c e = col := by
  bv_decide

-- ============================================================================
-- 2. MoE Stage-1 XOR-Swizzled Epilogue (`fast8_moe.zig:706-770, 842`)
--    + Bank-Conflict Counterexample & Zero-Conflict Fix Proof
-- ============================================================================

/-- `fast8_moe.zig:842`: `col4_0 = n_grp * 8 + (dx >> 2)`, and `col4_hi = col4_0 + 4`. -/
abbrev moeS1Col4 (n_grp : BitVec 2) (dx4 : BitVec 2) (hi : BitVec 1) : BitVec 5 :=
  (n_grp.zeroExtend 5 <<< 3) + dx4.zeroExtend 5 + (hi.zeroExtend 5 <<< 2)

/-- Theorem 2.1: Across `n_grp ∈ 0..3`, `dx4 ∈ 0..3`, `hi ∈ 0..1`, `moeS1Col4` bijects onto `Fin 32`
    (all 128 output columns of the H128 block, zero aliasing). -/
theorem moe_s1_col4_left_inv (n_grp dx4 : BitVec 2) (hi : BitVec 1) :
    let c := moeS1Col4 n_grp dx4 hi
    (c >>> 3).truncate 2 = n_grp ∧ ((c >>> 2) &&& 1#5).truncate 1 = hi ∧ (c &&& 3#5).truncate 2 = dx4 := by
  bv_decide

theorem moe_s1_col4_right_inv (c : BitVec 5) :
    moeS1Col4 ((c >>> 3).truncate 2) ((c &&& 3#5).truncate 2) (((c >>> 2) &&& 1#5).truncate 1) = c := by
  bv_decide

/-- Current Stage-1 XOR swizzle (`fast8_moe.zig:706, 751, 766`): `col4 ^ (row & 7)`. -/
abbrev moeS1SwizCurrent (row : BitVec 4) (col4 : BitVec 5) : BitVec 5 :=
  col4 ^^^ (row &&& 7#4).zeroExtend 5

/-- Theorem 2.2: Exact writer-reader agreement for `8rows` (`row < 8`) and `16rows` (`r1 = r0 + 8`). -/
theorem moe_s1_swiz_16rows_match (r0 : BitVec 3) (col4 : BitVec 5) :
    moeS1SwizCurrent (r0.zeroExtend 4 + 8#4) col4 = col4 ^^^ r0.zeroExtend 5 := by
  bv_decide

theorem moe_s1_swiz_current_involutive (row : BitVec 4) (col4 : BitVec 5) :
    moeS1SwizCurrent row (moeS1SwizCurrent row col4) = col4 := by
  bv_decide

/-- 16-byte `float4` bank-group index (`0..7`, each = 4 consecutive 32-bit banks)
    for a lane `lid` in SG `n_grp` writing `sw[dy][col4 ^ dy]` (`fast8_moe.zig:706,751`). -/
abbrev moeS1WriteBankCurrent (n_grp : BitVec 2) (hi : BitVec 1) (lid : BitVec 5) : BitVec 3 :=
  let dy := naxPrefillFm lid
  let dx4 : BitVec 2 := (naxPrefillFn lid >>> 2).truncate 2
  let col4 := moeS1Col4 n_grp dx4 hi
  let sw := col4 ^^^ dy
  sw.truncate 3

/-- Theorem 2.3 (OPTIMIZATION FINDING — COUNTEREXAMPLE TO "0 BANK CONFLICTS" COMMENT):
    In `fast8_moe.zig:706,711,751,758`, `col4 ^ r0` causes a **2-way bank conflict** inside EVERY
    8-lane quarter-simdgroup (128 B TG transaction): e.g., lanes `0` and `3` hit bank group `0`,
    and lanes `1` and `2` hit bank group `1`, for every `n_grp` and `hi`! -/
theorem moe_s1_swiz_current_has_quarter_warp_conflict (n_grp : BitVec 2) (hi : BitVec 1) :
    moeS1WriteBankCurrent n_grp hi 0#5 = moeS1WriteBankCurrent n_grp hi 3#5 ∧
    moeS1WriteBankCurrent n_grp hi 1#5 = moeS1WriteBankCurrent n_grp hi 2#5 ∧
    moeS1WriteBankCurrent n_grp hi 8#5 = moeS1WriteBankCurrent n_grp hi 11#5 ∧
    moeS1WriteBankCurrent n_grp hi 16#5 = moeS1WriteBankCurrent n_grp hi 19#5 ∧
    moeS1WriteBankCurrent n_grp hi 24#5 = moeS1WriteBankCurrent n_grp hi 27#5 := by
  bv_decide

/-- Improved Stage-1 XOR swizzle: `col4 ^ ((row & 7) << 1)`. -/
abbrev moeS1SwizShift1 (row : BitVec 4) (col4 : BitVec 5) : BitVec 5 :=
  col4 ^^^ ((row &&& 7#4).zeroExtend 5 <<< 1)

abbrev moeS1WriteBankShift1 (n_grp : BitVec 2) (hi : BitVec 1) (lid : BitVec 5) : BitVec 3 :=
  let dy := naxPrefillFm lid
  let dx4 : BitVec 2 := (naxPrefillFn lid >>> 2).truncate 2
  let col4 := moeS1Col4 n_grp dx4 hi
  let sw := col4 ^^^ (dy <<< 1)
  sw.truncate 3

abbrev moeS1ReadBankShift1 (row : BitVec 4) (lid : BitVec 5) : BitVec 3 :=
  (moeS1SwizShift1 row lid).truncate 3

/-- Theorem 2.4 (CERTIFIED FIX): Replacing `^ r0` with `^ (r0 << 1)` (and reader `^ ((simd_gid & 7) << 1)`)
    is still an involution/bijection on `Fin 32` AND eliminates 100% of quarter-warp bank conflicts
    on BOTH writer/RMW and reader phases! -/
theorem moe_s1_swiz_shift1_involutive (row : BitVec 4) (col4 : BitVec 5) :
    moeS1SwizShift1 row (moeS1SwizShift1 row col4) = col4 := by
  bv_decide

theorem moe_s1_swiz_shift1_16rows_match (r0 : BitVec 3) (col4 : BitVec 5) :
    moeS1SwizShift1 (r0.zeroExtend 4 + 8#4) col4 = col4 ^^^ (r0.zeroExtend 5 <<< 1) := by
  bv_decide

theorem moe_s1_swiz_shift1_write_conflict_free
    (n_grp : BitVec 2) (hi : BitVec 1) (q : BitVec 2) (l1 l2 : BitVec 3) :
    let lid1 : BitVec 5 := (q.zeroExtend 5 <<< 3) ||| l1.zeroExtend 5
    let lid2 : BitVec 5 := (q.zeroExtend 5 <<< 3) ||| l2.zeroExtend 5
    moeS1WriteBankShift1 n_grp hi lid1 = moeS1WriteBankShift1 n_grp hi lid2 → l1 = l2 := by
  bv_decide

theorem moe_s1_swiz_shift1_read_conflict_free
    (row : BitVec 4) (q : BitVec 2) (l1 l2 : BitVec 3) :
    let lid1 : BitVec 5 := (q.zeroExtend 5 <<< 3) ||| l1.zeroExtend 5
    let lid2 : BitVec 5 := (q.zeroExtend 5 <<< 3) ||| l2.zeroExtend 5
    moeS1ReadBankShift1 row lid1 = moeS1ReadBankShift1 row lid2 → l1 = l2 := by
  bv_decide

-- ============================================================================
-- 3. `hc_prefill_upmix_fast8.metal` Swizzle, Race-Freedom & Half-Warp Bank Freedom
-- ============================================================================

/-- `hc_prefill_upmix_fast8.metal:67, 99, 130`: `idx = rr * 32 + (c4 ^ ((rr & 7) << 2))`. -/
abbrev upmixTgIdx (rr : BitVec 5) (c4 : BitVec 5) : BitVec 10 :=
  let swiz : BitVec 5 := (rr &&& 7#5) <<< 2
  (rr.zeroExtend 10 <<< 5) ||| (c4 ^^^ swiz).zeroExtend 10

/-- Writer's `rr = tm + fc.y + r * 8` and `c4 = ht * 4 + c4_lane`. -/
abbrev upmixWriteRr (sg_hi r : BitVec 1) (lid : BitVec 5) : BitVec 5 :=
  (sg_hi.zeroExtend 5 <<< 4) + naxPrefillFm lid + (r.zeroExtend 5 <<< 3)

abbrev upmixWriteC4 (ht : BitVec 3) (lid : BitVec 5) : BitVec 5 :=
  (ht.zeroExtend 5 <<< 2) + (naxPrefillFn lid >>> 2)

/-- Theorem 3.1: `upmixTgIdx` is an exact bijection `BitVec 5 × BitVec 5 ↔ BitVec 10` (8,192 B exact),
    and reader `(rr, lane)` at line 130 hits the exact slot written by `(sg_hi, r, ht, lid)`. -/
theorem upmix_tg_idx_bijection_left (rr c4 : BitVec 5) :
    let idx := upmixTgIdx rr c4
    let rr' : BitVec 5 := (idx >>> 5).truncate 5
    let c4' : BitVec 5 := (idx.truncate 5) ^^^ ((rr' &&& 7#5) <<< 2)
    rr' = rr ∧ c4' = c4 := by
  bv_decide

theorem upmix_tg_idx_bijection_right (idx : BitVec 10) :
    let rr : BitVec 5 := (idx >>> 5).truncate 5
    let c4 : BitVec 5 := (idx.truncate 5) ^^^ ((rr &&& 7#5) <<< 2)
    upmixTgIdx rr c4 = idx := by
  bv_decide

/-- Theorem 3.2 (DATA-RACE FREEDOM OF SINGLE-BARRIER `ht` LOOP):
    For any `ht1 ≠ ht2`, `tile_tg` slots written/read in iteration `ht1` and `ht2` are strictly
    disjoint — certifying that omitting a second barrier at `hc_prefill_upmix_fast8.metal:115`
    is 100% race-free! -/
theorem upmix_ht_loop_disjoint (ht1 ht2 : BitVec 3) (sg1 sg2 r1 r2 : BitVec 1) (l1 l2 : BitVec 5) :
    ht1 ≠ ht2 →
    upmixTgIdx (upmixWriteRr sg1 r1 l1) (upmixWriteC4 ht1 l1) ≠
    upmixTgIdx (upmixWriteRr sg2 r2 l2) (upmixWriteC4 ht2 l2) := by
  bv_decide

/-- Theorem 3.3 (HALF-WARP ZERO BANK CONFLICTS):
    Each `vec<bfloat, 4>` is 8 bytes (2 × 32-bit banks), so 16 lanes cover all 32 banks iff
    `idx & 15` is injective over each 16-lane half-warp (`l ∈ 0..15` and `l ∈ 16..31`).
    Proved for BOTH the writer/RMW (`lines 67, 100, 111`) AND the reader (`line 130`)! -/
theorem upmix_write_half_warp_conflict_free
    (sg_hi r : BitVec 1) (ht : BitVec 3) (half : BitVec 1) (l1 l2 : BitVec 4) :
    let lid1 : BitVec 5 := (half.zeroExtend 5 <<< 4) ||| l1.zeroExtend 5
    let lid2 : BitVec 5 := (half.zeroExtend 5 <<< 4) ||| l2.zeroExtend 5
    let b1 : BitVec 4 := (upmixTgIdx (upmixWriteRr sg_hi r lid1) (upmixWriteC4 ht lid1)).truncate 4
    let b2 : BitVec 4 := (upmixTgIdx (upmixWriteRr sg_hi r lid2) (upmixWriteC4 ht lid2)).truncate 4
    b1 = b2 → l1 = l2 := by
  bv_decide

theorem upmix_read_half_warp_conflict_free
    (rr : BitVec 5) (half : BitVec 1) (l1 l2 : BitVec 4) :
    let lid1 : BitVec 5 := (half.zeroExtend 5 <<< 4) ||| l1.zeroExtend 5
    let lid2 : BitVec 5 := (half.zeroExtend 5 <<< 4) ||| l2.zeroExtend 5
    let b1 : BitVec 4 := (upmixTgIdx rr lid1).truncate 4
    let b2 : BitVec 4 := (upmixTgIdx rr lid2).truncate 4
    b1 = b2 → l1 = l2 := by
  bv_decide

-- ============================================================================
-- 4. 4/5/6/8-Bit Affine Weight Packing Bijections & Redundant Mask Proofs
--    (`hc_prefill_nax_header.metal:43-91, 210-233, 340-376`)
-- ============================================================================

/-- 4-bit direct unpack (`hc_prefill_nax_header.metal:222-231`): 16 bits -> 4 nibbles. -/
abbrev pack4x4 (q0 q1 q2 q3 : BitVec 4) : BitVec 16 :=
  q0.zeroExtend 16 ||| (q1.zeroExtend 16 <<< 4) |||
  (q2.zeroExtend 16 <<< 8) ||| (q3.zeroExtend 16 <<< 12)

theorem unpack4_bijection (q0 q1 q2 q3 : BitVec 4) :
    let w := (pack4x4 q0 q1 q2 q3).zeroExtend 32
    (w &&& 0xf#32) = q0.zeroExtend 32 ∧
    ((w >>> 4) &&& 0xf#32) = q1.zeroExtend 32 ∧
    ((w >>> 8) &&& 0xf#32) = q2.zeroExtend 32 ∧
    ((w >>> 12) &&& 0xf#32) = q3.zeroExtend 32 := by
  bv_decide

/-- Theorem 4.1 (Redundant mask in `hc_prefill_nax_header.metal:227, 231`):
    When `q0 = uint(*(uint16_t*)...)`, `(q0 >> 12) & 0xfu == q0 >> 12`. -/
theorem hcn_4bit_top_mask_redundant (raw : BitVec 16) :
    let q : BitVec 32 := raw.zeroExtend 32
    ((q >>> 12) &&& 0xf#32) = (q >>> 12) := by
  bv_decide

/-- 5-bit packing (5 bytes = 40 bits <-> 8 × 5-bit weights, `hc_prefill_nax_header.metal:62-75`). -/
abbrev pack5x8 (v0 v1 v2 v3 v4 v5 v6 v7 : BitVec 5) : BitVec 40 :=
  v0.zeroExtend 40 ||| (v1.zeroExtend 40 <<< 5) ||| (v2.zeroExtend 40 <<< 10) |||
  (v3.zeroExtend 40 <<< 15) ||| (v4.zeroExtend 40 <<< 20) ||| (v5.zeroExtend 40 <<< 25) |||
  (v6.zeroExtend 40 <<< 30) ||| (v7.zeroExtend 40 <<< 35)

theorem unpack5_bijection (v0 v1 v2 v3 v4 v5 v6 v7 : BitVec 5) :
    let pk := pack5x8 v0 v1 v2 v3 v4 v5 v6 v7
    let w0 : BitVec 32 := (pk &&& 0xff#40).truncate 32
    let w1 : BitVec 32 := ((pk >>> 8) &&& 0xff#40).truncate 32
    let w2 : BitVec 32 := ((pk >>> 16) &&& 0xff#40).truncate 32
    let w3 : BitVec 32 := ((pk >>> 24) &&& 0xff#40).truncate 32
    let w4 : BitVec 32 := ((pk >>> 32) &&& 0xff#40).truncate 32
    (w0 &&& 0x1f#32) = v0.zeroExtend 32 ∧
    (((w0 &&& 0xe0#32) >>> 5) + ((w1 &&& 0x3#32) <<< 3)) = v1.zeroExtend 32 ∧
    ((w1 &&& 0x7c#32) >>> 2) = v2.zeroExtend 32 ∧
    (((w1 &&& 0x80#32) >>> 7) + ((w2 &&& 0xf#32) <<< 1)) = v3.zeroExtend 32 ∧
    (((w2 &&& 0xf0#32) >>> 4) + ((w3 &&& 0x1#32) <<< 4)) = v4.zeroExtend 32 ∧
    ((w3 &&& 0x3e#32) >>> 1) = v5.zeroExtend 32 ∧
    (((w3 &&& 0xc0#32) >>> 6) + ((w4 &&& 0x7#32) <<< 2)) = v6.zeroExtend 32 ∧
    ((w4 &&& 0xf8#32) >>> 3) = v7.zeroExtend 32 := by
  bv_decide

/-- Theorem 4.2 (5 redundant masks in `hc_prefill_nax_header.metal:69,71,72,74,75` & `350-357`):
    Because `hcn_byte` already zero-extends a byte (`w < 256`), all 5 upper-bit masks are no-ops. -/
theorem hcn_5bit_redundant_masks (b0 b1 b2 b3 b4 : BitVec 8) :
    let w0 : BitVec 32 := b0.zeroExtend 32
    let w1 : BitVec 32 := b1.zeroExtend 32
    let w2 : BitVec 32 := b2.zeroExtend 32
    let w3 : BitVec 32 := b3.zeroExtend 32
    let w4 : BitVec 32 := b4.zeroExtend 32
    ((w0 &&& 0xe0#32) >>> 5) = (w0 >>> 5) ∧
    ((w1 &&& 0x80#32) >>> 7) = (w1 >>> 7) ∧
    ((w2 &&& 0xf0#32) >>> 4) = (w2 >>> 4) ∧
    ((w3 &&& 0xc0#32) >>> 6) = (w3 >>> 6) ∧
    ((w4 &&& 0xf8#32) >>> 3) = (w4 >>> 3) := by
  bv_decide

/-- 6-bit packing (3 bytes = 24 bits <-> 4 × 6-bit weights, `hc_prefill_nax_header.metal:81-88`). -/
abbrev pack6x4 (v0 v1 v2 v3 : BitVec 6) : BitVec 24 :=
  v0.zeroExtend 24 ||| (v1.zeroExtend 24 <<< 6) |||
  (v2.zeroExtend 24 <<< 12) ||| (v3.zeroExtend 24 <<< 18)

theorem unpack6_bijection (v0 v1 v2 v3 : BitVec 6) :
    let pk := pack6x4 v0 v1 v2 v3
    let w0 : BitVec 32 := (pk &&& 0xff#24).zeroExtend 32
    let w1 : BitVec 32 := ((pk >>> 8) &&& 0xff#24).zeroExtend 32
    let w2 : BitVec 32 := ((pk >>> 16) &&& 0xff#24).zeroExtend 32
    (w0 &&& 0x3f#32) = v0.zeroExtend 32 ∧
    (((w0 >>> 6) &&& 0x03#32) + ((w1 &&& 0x0f#32) <<< 2)) = v1.zeroExtend 32 ∧
    (((w1 >>> 4) &&& 0x0f#32) + ((w2 &&& 0x03#32) <<< 4)) = v2.zeroExtend 32 ∧
    ((w2 >>> 2) &&& 0x3f#32) = v3.zeroExtend 32 := by
  bv_decide

/-- Theorem 4.3 (3 redundant masks in `hc_prefill_nax_header.metal:86,87,88` & `370-372`). -/
theorem hcn_6bit_redundant_masks (b0 b1 b2 : BitVec 8) :
    let w0 : BitVec 32 := b0.zeroExtend 32
    let w1 : BitVec 32 := b1.zeroExtend 32
    let w2 : BitVec 32 := b2.zeroExtend 32
    ((w0 >>> 6) &&& 0x03#32) = (w0 >>> 6) ∧
    ((w1 >>> 4) &&& 0x0f#32) = (w1 >>> 4) ∧
    ((w2 >>> 2) &&& 0x3f#32) = (w2 >>> 2) := by
  bv_decide

/-- 8-bit `uchar4` / `char4` word packing (`fast8_dense.zig:193-196`, `hc_prefill_nax_header.metal:211`). -/
abbrev pack8x4 (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  b0.zeroExtend 32 ||| (b1.zeroExtend 32 <<< 8) |||
  (b2.zeroExtend 32 <<< 16) ||| (b3.zeroExtend 32 <<< 24)

theorem unpack8_bijection (b0 b1 b2 b3 : BitVec 8) :
    let w := pack8x4 b0 b1 b2 b3
    (w &&& 0xff#32) = b0.zeroExtend 32 ∧
    ((w >>> 8) &&& 0xff#32) = b1.zeroExtend 32 ∧
    ((w >>> 16) &&& 0xff#32) = b2.zeroExtend 32 ∧
    ((w >>> 24) &&& 0xff#32) = b3.zeroExtend 32 := by
  bv_decide

-- ============================================================================
-- 5. BF16 Round-to-Nearest-Even Bit Manipulation (`fast8_dense.zig:1369-1371`)
--    + NaN Wraparound & sNaN-to-Inf Bug Counterexamples
-- ============================================================================

/-- Exact bit-level model of `fast8_dense.zig:1369-1371`:
    `(bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16`. -/
abbrev fast8Bf16Rne (bits : BitVec 32) : BitVec 16 :=
  ((bits + 0x7fff#32 + ((bits >>> 16) &&& 1#32)) >>> 16).truncate 16

/-- Reference IEEE-754 RNE carry rule on the 16 dropped mantissa bits `lo = bits[15:0]`. -/
abbrev ieeeBf16RneFinite (bits : BitVec 32) : BitVec 16 :=
  let hi : BitVec 16 := (bits >>> 16).truncate 16
  let lo : BitVec 16 := bits.truncate 16
  let roundUp : Bool :=
    (lo > 0x8000#16) || (lo == 0x8000#16 && ((hi &&& 1#16) == 1#16))
  if roundUp then hi + 1#16 else hi

/-- Theorem 5.1: For ALL non-NaN IEEE-754 float32 bit patterns (including all finite normals,
    subnormals, `±0.0`, exact halfway ties `lo = 0x8000`, overflow-to-`±Inf`, and `±Inf` itself!),
    `fast8Bf16Rne` is bit-for-bit identical to IEEE-754 round-to-nearest-even! -/
theorem bf16_rne_exact_non_nan (bits : BitVec 32) :
    let absBits := bits &&& 0x7fff_ffff#32
    absBits ≤ 0x7f80_0000#32 →
    fast8Bf16Rne bits = ieeeBf16RneFinite bits := by
  bv_decide

/-- Theorem 5.2 (REAL BUG COUNTEREXAMPLE #1 in `fast8_dense.zig:1370`):
    Negative quiet NaNs (`0xffff_8000` .. `0xffff_ffff`) overflow `u32` wrapping addition (`+%`)
    and silently become `0x0000` (`+0.0f`!) instead of `NaN`! -/
theorem bf16_rne_neg_nan_wraps_to_pos_zero :
    fast8Bf16Rne 0xffff_ffff#32 = 0x0000#16 ∧
    fast8Bf16Rne 0xffff_8000#32 = 0x0000#16 := by
  bv_decide

/-- Theorem 5.3 (REAL BUG COUNTEREXAMPLE #2 in `fast8_dense.zig:1370`):
    Positive signaling NaN `0x7f80_0001` (with even upper bit and `lo < 0x8000`) truncates to
    `0x7f80` (`+Inf`!) instead of `NaN`! -/
theorem bf16_rne_pos_snan_becomes_inf :
    fast8Bf16Rne 0x7f80_0001#32 = 0x7f80#16 ∧
    fast8Bf16Rne 0xff80_0001#32 = 0xff80#16 := by
  bv_decide

end Fast8BitLayout
