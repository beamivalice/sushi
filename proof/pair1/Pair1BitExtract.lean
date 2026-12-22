/-
  Pair1BitExtract.lean — Formal verification of Sushi EXL3 PAIR1-W16 & PAIR1-W18
  bit-slice layout, pack/unpack bijection, 64-bit / 32-bit funnel-shift extractors,
  simdgroup shuffle-rotate-up circular reuse, and certified Metal optimizations.

  Verified against origin/main (commit 0ad4d62e0, including #1084 PAIR1-W18):
    - src/encoder/encode.zig            (`packStates`)
    - src/trellis/expert_trellis.zig    (`Rate.bitEnd`, `unpackTile`, `decodeTile` W18)
    - src/trellis/kernel_source.zig     (`exl3_end`, `exl3_window`, `exl3_lane_sh`,
                                         `exl3_lane`, `exl3_lane_word`, `exl3_pair_window`)
    - src/trellis/kernels_source_f16.zig (`smat_group`, `nax_end`, `nax_sh`, `nax_wfrag_k`)
    - src/tensor/metallib_trellis_common.zig (`exl3_lane_fc`, `exl3_lane_word_fc`)

  Zero `sorry`, zero custom axioms, zero `native_decide`.
-/

namespace Pair1BitExtract

-- ============================================================================
-- Section 1: Rate Geometry, BitVec Builder & Circular Bitstream Model
-- ============================================================================

/-- All 21 admitted PAIR1 rates: even `n` from 24 (1.5 bpw) to 64 (4.0 bpw). -/
def pair1Rates : List Nat :=
  [24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64]

/-- All 11 admitted PAIR1-W18 rates: even `n` from 44 (2.75 bpw) to 64 (4.0 bpw). -/
def pair1W18Rates : List Nat :=
  [44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64]

/-- One past the last bit of weight `t`'s codeword window (`Rate.bitEnd`). -/
@[inline] def bitEnd (N t : Nat) : Nat := ((t + 1) * N) / 16

/-- Number of fresh bits consumed by weight `t` (`Rate.freshBits`). -/
@[inline] def freshBits (N t : Nat) : Nat :=
  bitEnd N t - (if t == 0 then 0 else bitEnd N (t - 1))

/-- Eight-weight lane shift (`exl3_lane_sh`). -/
@[inline] def laneSh (N j : Nat) : Nat := N / 2 - bitEnd N j

/-- NAX quad end bit (`nax_end`). -/
@[inline] def naxEnd (N b j : Nat) : Nat := ((2 * b + j + 1) * N) / 16

/-- NAX quad intra-group shift (`nax_sh`). -/
@[inline] def naxSh (N b j : Nat) : Nat := naxEnd N b 5 - naxEnd N b j

/-- Lowest set bit of `W` (`W & (0u - W)`). -/
@[inline] def lowBit (W : Nat) : Nat := (BitVec.ofNat 32 W &&& (-BitVec.ofNat 32 W)).toNat

/-- Construct a `BitVec w` from a bit predicate `f : Nat → Bool`. -/
def mkBV (w : Nat) (f : Nat → Bool) : BitVec w :=
  BitVec.ofNat w (go w 0)
where
  go : Nat → Nat → Nat
    | 0, acc => acc
    | i + 1, acc => go i (acc * 2 + if f i then 1 else 0)

private theorem testBit_mul2_add_bit (acc : Nat) (b : Bool) (m : Nat) :
    (acc * 2 + if b then 1 else 0).testBit (m + 1) = acc.testBit m := by
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
    rw [Nat.testBit_succ, Nat.mul_div_cancel _ (by omega)]
  · simp only [↓reduceIte]
    rw [Nat.testBit_succ]
    have : (acc * 2 + 1) / 2 = acc := by omega
    rw [this]

private theorem mkBV_go_testBit (f : Nat → Bool) :
    ∀ n acc k, (mkBV.go f n acc).testBit k = if k < n then f k else acc.testBit (k - n)
  | 0, acc, k => by simp [mkBV.go]
  | n + 1, acc, k => by
    simp only [mkBV.go, mkBV_go_testBit f n]
    by_cases h : k < n
    · have h' : k < n + 1 := by omega
      simp [h, h']
    · by_cases heq : k = n
      · subst heq
        simp only [Nat.lt_irrefl, ↓reduceIte, Nat.lt_add_one, Nat.sub_self, Nat.testBit_zero]
        cases f k <;> simp <;> omega
      · have h1 : ¬ (k < n + 1) := by omega
        have h2 : k - n = (k - (n + 1)) + 1 := by omega
        simp only [h, h1, ↓reduceIte, h2]
        exact testBit_mul2_add_bit acc (f n) (k - (n + 1))

theorem mkBV_getLsbD (w : Nat) (f : Nat → Bool) (k : Nat) (hk : k < w) :
    (mkBV w f).getLsbD k = f k := by
  unfold mkBV
  rw [BitVec.getLsbD_ofNat]
  simp only [hk, decide_true, Bool.true_and, mkBV_go_testBit, ↓reduceIte]

private theorem getLsbD_truncate_eq {w : Nat} (v : BitVec w) (n k : Nat) :
    (v.truncate n).getLsbD k = (decide (k < n) && v.getLsbD k) := by
  rw [BitVec.truncate_eq_setWidth, BitVec.getLsbD_setWidth]

/-- Canonical circular bitstream bit at position `p` in a tile of `W = N/2` 32-bit words.
    Bit `p` (mod `16 * N`) sits at MSB-first position `31 - (p' % 32)` of word `p' / 32`. -/
def streamBit (words : Nat → BitVec 32) (N p : Nat) : Bool :=
  let p' := p % (16 * N)
  (words (p' / 32)).getLsbD (31 - p' % 32)

theorem streamBit_mod (words : Nat → BitVec 32) (N p : Nat) :
    streamBit words N (p % (16 * N)) = streamBit words N p := by
  unfold streamBit; simp

theorem streamBit_add_period (words : Nat → BitVec 32) (N p : Nat) :
    streamBit words N (p + 16 * N) = streamBit words N p := by
  unfold streamBit; simp

/-- Canonical `width`-bit codeword ending at `bitEnd N t` in the circular `16 * N`-bit stream. -/
def canonicalCW (words : Nat → BitVec 32) (N t width : Nat) : BitVec 32 :=
  mkBV 32 fun i =>
    if i < width then streamBit words N (bitEnd N t + 16 * N - 1 - i) else false

/-- Mask to `width` low bits (`width ∈ {16, 18}`). -/
@[inline] def maskW (width : Nat) (x : BitVec 32) : BitVec 32 :=
  x &&& BitVec.ofNat 32 ((1 <<< width) - 1)

/-- Core algebraic invariant: bitvector `v` holds `L` contiguous circular stream bits
    ending at `endPos` (so LSB bit `k < L` is stream bit `(endPos - 1 - k) mod (16 * N)`). -/
def HoldsStream {w : Nat} (words : Nat → BitVec 32) (N endPos L : Nat) (v : BitVec w) : Prop :=
  ∀ k, k < L → v.getLsbD k = streamBit words N (endPos + 16 * N - 1 - k)

private theorem mem_two {x : Nat} (h : x < 2) : x ∈ [0, 1] := by
  rcases (by omega : x = 0 ∨ x = 1) with rfl | rfl <;> simp

private theorem mem_four {x : Nat} (h : x < 4) : x ∈ [0, 1, 2, 3] := by
  rcases (by omega : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3) with rfl | rfl | rfl | rfl <;> simp

private theorem prev_wrap_eq (x W : Nat) (hx : x < W) :
    (if (x == 0) = true then W - 1 else x - 1) = (x + W - 1) % W := by
  by_cases hz : x = 0
  · subst hz; simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_add]
    exact (Nat.mod_eq_of_lt (by omega)).symm
  · simp only [beq_iff_eq, hz, ↓reduceIte]
    have h1 : x + W - 1 = (x - 1) + W := by omega
    rw [h1, Nat.add_mod_right]
    exact (Nat.mod_eq_of_lt (by omega)).symm

-- ============================================================================
-- Section 2: `packStates` / `wordU32` Exact Pack/Unpack Bijection
-- ============================================================================

/-- Halfword index and bit position written by `src/encoder/encode.zig:packStates`. -/
@[inline] def packHalfIndex (p : Nat) : Nat :=
  (p / 32) * 2 + (if p % 32 < 16 then 1 else 0)

@[inline] def packHalfBit (p : Nat) : Nat :=
  15 - (p % 16)

/-- Combine two little-endian `u16` halfwords into a `u32` (`expert_trellis.zig:wordU32`). -/
@[inline] def wordU32 (lo hi : BitVec 16) : BitVec 32 :=
  (lo.setWidth 32) ||| ((hi.setWidth 32) <<< 16)

/-- Theorem 1a: `packStates` writes strictly inside `[0, N)` (zero cross-tile write bleed). -/
theorem packStates_in_bounds (N p : Nat) (hEven : N % 2 = 0) (hp : p < 16 * N) :
    packHalfIndex p < N := by
  unfold packHalfIndex
  by_cases h : p % 32 < 16 <;> simp [h] <;> omega

/-- Theorem 1b: `packStates` followed by `wordU32` maps stream bit `p` bijectively to
    `(wordIdx = p / 32, bitPos = 31 - p % 32)`. -/
theorem packStates_bit_bijection (p : Nat) :
    let w := p / 32
    let isHi := p % 32 < 16
    let u32Bit := (if isHi then 16 else 0) + packHalfBit p
    packHalfIndex p = 2 * w + (if isHi then 1 else 0) ∧ u32Bit = 31 - (p % 32) := by
  dsimp [packHalfIndex, packHalfBit]
  by_cases h : p % 32 < 16 <;> simp [h] <;> omega

/-- Theorem 1c: `bitEnd N` partitions `[0, 16 * N)` monotonically across `t ∈ 0..255`. -/
theorem bitEnd_partition (N : Nat) (_hN : N > 0) :
    bitEnd N 255 = 16 * N ∧
    (∀ t, bitEnd N t ≤ bitEnd N (t + 1)) := by
  refine ⟨?_, ?_⟩
  · unfold bitEnd; omega
  · intro t; unfold bitEnd
    exact Nat.div_le_div_right (Nat.mul_le_mul_right N (by omega))

/-- Theorem 1d (Symbolic exact partition): For ANY `N > 0` and ANY stream position `p < 16 * N`,
    there exists a UNIQUE weight `t < 256` whose fresh-bit interval `[prevEnd t, bitEnd N t)`
    contains `p` (zero gaps, zero double-writes!). -/
theorem packStates_unique_owner (N p : Nat) (hN : N > 0) (hp : p < 16 * N) :
    ∃ t, t < 256 ∧
      (if t = 0 then 0 else bitEnd N (t - 1)) ≤ p ∧
      p < bitEnd N t ∧
      ∀ t', t' < 256 →
        (if t' = 0 then 0 else bitEnd N (t' - 1)) ≤ p → p < bitEnd N t' → t' = t := by
  have ht0_lt : (16 * p + 15) / N < 256 := Nat.div_lt_of_lt_mul (by omega)
  have hdiv_mod : N * ((16 * p + 15) / N) + (16 * p + 15) % N = 16 * p + 15 :=
    Nat.div_add_mod (16 * p + 15) N
  have hmod_lt : (16 * p + 15) % N < N := Nat.mod_lt (16 * p + 15) hN
  have ht0_le : (16 * p + 15) / N * N ≤ 16 * p + 15 := by
    rw [Nat.mul_comm ((16 * p + 15) / N) N]; omega
  have ht0_gt : 16 * p + 15 < ((16 * p + 15) / N + 1) * N := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ((16 * p + 15) / N) N]; omega
  have ht0_ge0 : 0 ≤ (16 * p + 15) / N := Nat.zero_le _
  refine ⟨(16 * p + 15) / N, ht0_lt, ?_, ?_, ?_⟩
  · by_cases hz : (16 * p + 15) / N = 0
    · simp [hz]
    · simp only [hz, ↓reduceIte]
      unfold bitEnd
      have h1 : (16 * p + 15) / N - 1 + 1 = (16 * p + 15) / N := by omega
      rw [h1]; omega
  · unfold bitEnd; omega
  · intro t' _ hlo hhi
    unfold bitEnd at hhi
    have hhi' : 16 * p + 15 < N * (t' + 1) := by
      have : (t' + 1) * N = N * (t' + 1) := Nat.mul_comm (t' + 1) N
      omega
    have hge : (16 * p + 15) / N ≤ t' := by
      have hlt : (16 * p + 15) / N < t' + 1 := Nat.div_lt_of_lt_mul hhi'
      omega
    by_cases htz : t' = 0
    · subst htz; omega
    · simp only [htz, ↓reduceIte] at hlo
      unfold bitEnd at hlo
      have h1 : t' - 1 + 1 = t' := by omega
      rw [h1] at hlo
      have hlo' : t' * N ≤ 16 * p + 15 := by omega
      have hle : t' ≤ (16 * p + 15) / N := (Nat.le_div_iff_mul_le hN).mpr hlo'
      omega

/-- Theorem 1e: `wordU32` bit extraction matches `packStates` halfword placement bit-for-bit. -/
theorem wordU32_getLsbD (lo hi : BitVec 16) (k : Nat) (hk : k < 32) :
    (wordU32 lo hi).getLsbD k =
      if k < 16 then lo.getLsbD k else hi.getLsbD (k - 16) := by
  unfold wordU32
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
  by_cases h : k < 16
  · simp [h, hk]
  · have h3 : k - 16 < 32 := by omega
    have hlo : lo.getLsbD k = false := BitVec.getLsbD_of_ge lo k (by omega)
    simp [h, h3, hk, hlo]

/-- Pack a bitstream `bits : Nat → Bool` into 32-bit words via `packStates` placement. -/
def packWord (bits : Nat → Bool) (w : Nat) : BitVec 32 :=
  mkBV 32 fun i => bits (w * 32 + (31 - i))

/-- Theorem 1f (Exact pack/unpack inverse): `streamBit (packWord bits) N p = bits (p % (16 * N))`. -/
theorem streamBit_packWord_inverse (bits : Nat → Bool) (N p : Nat) :
    streamBit (packWord bits) N p = bits (p % (16 * N)) := by
  unfold streamBit packWord
  have hlt : 31 - p % (16 * N) % 32 < 32 := by omega
  rw [mkBV_getLsbD 32 _ _ hlt]
  congr 1
  have hmod := Nat.div_add_mod (p % (16 * N)) 32
  have hlt32 : p % (16 * N) % 32 < 32 := Nat.mod_lt _ (by omega)
  omega

-- ============================================================================
-- Section 3: Core 64-bit / 32-bit Funnel-Shift & `HoldsStream` Algebra
-- ============================================================================

/-- 64-bit right-shift funnel of `(hi << 32) | lo` by `s` (`exl3_window` base / `nax_funnel`). -/
@[inline] def funnel64 (lo hi : BitVec 32) (s : Nat) : BitVec 64 :=
  (((hi.setWidth 64) <<< 32) ||| (lo.setWidth 64)) >>> s

/-- 32-bit hardware funnel (`nax_funnel(late, early, s)`). -/
@[inline] def naxFunnel (late early : BitVec 32) (s : Nat) : BitVec 32 :=
  (funnel64 late early s).truncate 32

/-- Exact bit semantics of `funnel64` for every bit `k < 64`. -/
theorem funnel64_getLsbD (lo hi : BitVec 32) (s k : Nat) (_hk : k < 64) :
    (funnel64 lo hi s).getLsbD k =
      if k + s < 32 then lo.getLsbD (k + s)
      else if k + s < 64 then hi.getLsbD (k + s - 32)
      else false := by
  unfold funnel64
  rw [BitVec.getLsbD_ushiftRight]
  have hcomm : s + k = k + s := Nat.add_comm s k
  rw [hcomm]
  by_cases h64 : k + s < 64
  · simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth, h64,
               decide_true, Bool.true_and]
    by_cases h32 : k + s < 32
    · simp [h32]
    · have hsub : k + s - 32 < 64 := by omega
      have hlo : lo.getLsbD (k + s) = false := BitVec.getLsbD_of_ge lo (k + s) (by omega)
      simp [h32, hsub, hlo]
  · have hge32 : ¬ (k + s < 32) := by omega
    simp only [h64, hge32, ↓reduceIte]
    exact BitVec.getLsbD_of_ge _ (k + s) (by omega)

/-- Exact bit semantics of 32-bit `naxFunnel` for `k < 32`. -/
theorem naxFunnel_getLsbD (late early : BitVec 32) (s k : Nat) (hk : k < 32) :
    (naxFunnel late early s).getLsbD k =
      if k + s < 32 then late.getLsbD (k + s)
      else if k + s < 64 then early.getLsbD (k + s - 32)
      else false := by
  unfold naxFunnel
  rw [getLsbD_truncate_eq]
  simp only [hk, decide_true, Bool.true_and]
  exact funnel64_getLsbD late early s k (by omega)

/-- Fundamental circular-bitstream lemma: `funnel64` of two adjacent circular words
    `(words last, words prev)` shifted by `s = (32 - endPos % 32) % 32` holds `64 - s`
    exact contiguous circular bits ending at `endPos`! -/
theorem funnel64_holdsStream (words : Nat → BitVec 32) (N endPos : Nat)
    (hEven : N % 2 = 0) (hN : N > 0) (hEnd : endPos > 0) :
    let W := N / 2
    let last := ((endPos - 1) / 32) % W
    let prev := (last + W - 1) % W
    let s := (32 - endPos % 32) % 32
    HoldsStream words N endPos (64 - s) (funnel64 (words last) (words prev) s) := by
  intro W last prev s k hk
  have hW : W > 0 := by omega
  have hP : 16 * N = 32 * W := by omega
  have hs : s < 32 := Nat.mod_lt _ (by omega)
  have hk64 : k < 64 := by omega
  rw [funnel64_getLsbD _ _ _ _ hk64]
  unfold streamBit
  let q := (endPos - 1) / 32
  let r := (endPos - 1) % 32
  have hqr : 32 * q + r = endPos - 1 := Nat.div_add_mod (endPos - 1) 32
  have hr : r < 32 := Nat.mod_lt _ (by omega)
  have hs_eq : s = 31 - r := by
    have h1 : endPos = 32 * q + r + 1 := by omega
    have hmod : endPos % 32 = (r + 1) % 32 := by
      rw [h1, Nat.add_assoc]; exact Nat.mul_add_mod 32 q (r + 1)
    dsimp only [s]; rw [hmod]
    by_cases hr31 : r = 31
    · rw [hr31]
    · have : (r + 1) % 32 = r + 1 := Nat.mod_eq_of_lt (by omega)
      rw [this]; omega
  have hks64 : k + s < 64 := by omega
  by_cases h32 : k + s < 32
  · simp only [h32, ↓reduceIte]
    have hkr : k ≤ r := by omega
    have hpos : (endPos + 16 * N - 1 - k) % (16 * N) = (q % W) * 32 + (r - k) := by
      have h1 : endPos + 16 * N - 1 - k = 32 * q + (r - k) + 16 * N := by omega
      rw [h1, Nat.add_mod_right, hP]
      have hqdiv := Nat.div_add_mod q W
      have h2 : 32 * q + (r - k) = (q % W) * 32 + (r - k) + 32 * W * (q / W) := by
        calc 32 * q + (r - k) = 32 * (W * (q / W) + q % W) + (r - k) := by rw [hqdiv]
          _ = (q % W) * 32 + (r - k) + 32 * W * (q / W) := by
            rw [Nat.mul_add, ← Nat.mul_assoc]; omega
      rw [h2, Nat.add_mul_mod_self_left]
      exact Nat.mod_eq_of_lt (by have := Nat.mod_lt q hW; omega)
    rw [hpos]
    have hdiv : ((q % W) * 32 + (r - k)) / 32 = q % W := by omega
    have hmod' : ((q % W) * 32 + (r - k)) % 32 = r - k := by omega
    rw [hdiv, hmod']
    have hbit : k + s = 31 - (r - k) := by omega
    rw [hbit]
  · simp only [h32, hks64, ↓reduceIte]
    have hkr : k > r := by omega
    have hpos : (endPos + 16 * N - 1 - k) % (16 * N) = ((q % W + W - 1) % W) * 32 + (32 + r - k) := by
      have h1 : endPos + 16 * N - 1 - k = 32 * (q + W - 1) + (32 + r - k) := by omega
      rw [h1, hP]
      have hq1 : (q + W - 1) % W = (q % W + W - 1) % W := by
        have hqdiv := Nat.div_add_mod q W
        have h2 : q + W - 1 = (q % W + W - 1) + W * (q / W) := by omega
        rw [h2, Nat.add_mul_mod_self_left]
      have hqdiv := Nat.div_add_mod (q + W - 1) W
      have h2 : 32 * (q + W - 1) + (32 + r - k) =
          ((q + W - 1) % W) * 32 + (32 + r - k) + 32 * W * ((q + W - 1) / W) := by
        calc 32 * (q + W - 1) + (32 + r - k)
            = 32 * (W * ((q + W - 1) / W) + (q + W - 1) % W) + (32 + r - k) := by rw [hqdiv]
          _ = ((q + W - 1) % W) * 32 + (32 + r - k) + 32 * W * ((q + W - 1) / W) := by
            rw [Nat.mul_add, ← Nat.mul_assoc]; omega
      rw [h2, Nat.add_mul_mod_self_left, hq1]
      exact Nat.mod_eq_of_lt (by have := Nat.mod_lt (q % W + W - 1) hW; omega)
    rw [hpos]
    have hdiv : (((q % W + W - 1) % W) * 32 + (32 + r - k)) / 32 = (q % W + W - 1) % W := by omega
    have hmod' : (((q % W + W - 1) % W) * 32 + (32 + r - k)) % 32 = 32 + r - k := by omega
    rw [hdiv, hmod']
    have hbit : k + s - 32 = 31 - (32 + r - k) := by omega
    rw [hbit]

/-- `naxFunnel` always holds a full 32 contiguous circular bits (since `64 - s ≥ 33 ≥ 32`). -/
theorem naxFunnel_holdsStream (words : Nat → BitVec 32) (N endPos : Nat)
    (hEven : N % 2 = 0) (hN : N > 0) (hEnd : endPos > 0) :
    let W := N / 2
    let last := ((endPos - 1) / 32) % W
    let prev := (last + W - 1) % W
    let s := (32 - endPos % 32) % 32
    HoldsStream words N endPos 32 (naxFunnel (words last) (words prev) s) := by
  intro W last prev s k hk
  have hs : s < 32 := Nat.mod_lt _ (by omega)
  have hfun := funnel64_holdsStream words N endPos hEven hN hEnd k (by omega)
  unfold naxFunnel
  rw [getLsbD_truncate_eq]
  simp only [hk, decide_true, Bool.true_and]
  exact hfun

/-- `exl3_window` model (`kernel_source.zig:94-101`). -/
def exl3Window (words : Nat → BitVec 32) (endPos W : Nat) (full : Bool) : BitVec 64 :=
  let last := (endPos - 1) / 32
  let prev := if last == 0 then W - 1 else last - 1
  let third := if prev == 0 then W - 1 else prev - 1
  let s := (32 - endPos % 32) % 32
  let base := funnel64 (words last) (words prev) s
  if full then base ||| (((words third).setWidth 64 <<< 32) <<< (32 - s)) else base

/-- Exact bit semantics of `exl3Window`, including `s = 0` (`((w <<< 32) <<< 32) = 0`). -/
theorem exl3Window_getLsbD (words : Nat → BitVec 32) (endPos W : Nat) (full : Bool)
    (k : Nat) (hk : k < 64) :
    let last := (endPos - 1) / 32
    let prev := if last == 0 then W - 1 else last - 1
    let third := if prev == 0 then W - 1 else prev - 1
    let s := (32 - endPos % 32) % 32
    (exl3Window words endPos W full).getLsbD k =
      if k + s < 32 then (words last).getLsbD (k + s)
      else if k + s < 64 then (words prev).getLsbD (k + s - 32)
      else if full then (words third).getLsbD (k + s - 64)
      else false := by
  dsimp only [exl3Window]
  have hs_lt : (32 - endPos % 32) % 32 < 32 := Nat.mod_lt _ (by omega)
  generalize (32 - endPos % 32) % 32 = s at hs_lt ⊢
  generalize (endPos - 1) / 32 = last
  generalize (if (last == 0) = true then W - 1 else last - 1) = prev
  generalize (if (prev == 0) = true then W - 1 else prev - 1) = third
  cases full
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact funnel64_getLsbD (words last) (words prev) s k hk
  · simp only [↓reduceIte, BitVec.getLsbD_or, funnel64_getLsbD (words last) (words prev) s k hk,
               BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]
    by_cases h32 : k + s < 32
    · have hc : k < 32 - s ∨ (32 - s ≤ k ∧ k - (32 - s) < 32) := by omega
      rcases hc with hlt | ⟨hge, hlt2⟩
      · simp [h32, hlt]
      · have hnot : ¬ (k < 32 - s) := by omega
        simp [h32, hnot, hlt2]
    · by_cases h64 : k + s < 64
      · have hc : k < 32 - s ∨ (32 - s ≤ k ∧ k - (32 - s) < 32) := by omega
        rcases hc with hlt | ⟨hge, hlt2⟩
        · simp [h32, h64, hlt]
        · have hnot : ¬ (k < 32 - s) := by omega
          simp [h32, h64, hnot, hlt2]
      · have hnot1 : ¬ (k < 32 - s) := by omega
        have hnot2 : ¬ (k - (32 - s) < 32) := by omega
        have hlt1 : k - (32 - s) < 64 := by omega
        have hlt2 : k + s - 64 < 64 := by omega
        have heq : k - (32 - s) - 32 = k + s - 64 := by omega
        simp [h32, h64, hnot1, hnot2, hlt1, hlt2, hk, heq]

/-- `exl3Window` holds `64` bits when `full = true` and `64 - s` bits when `full = false`
    (provided `0 < endPos ≤ 16 * N`, so `last < W`). -/
theorem exl3Window_holdsStream (words : Nat → BitVec 32) (N endPos : Nat) (full : Bool)
    (hEven : N % 2 = 0) (hN : N ≥ 4) (hEnd : 0 < endPos) (hEndLe : endPos ≤ 16 * N) :
    let W := N / 2
    let s := (32 - endPos % 32) % 32
    HoldsStream words N endPos (if full then 64 else 64 - s) (exl3Window words endPos W full) := by
  intro W s k hk
  have hW : W ≥ 2 := by omega
  have hP : 16 * N = 32 * W := by omega
  have hs : s < 32 := Nat.mod_lt _ (by omega)
  have hlastLt : (endPos - 1) / 32 < W := by omega
  have hlastMod : ((endPos - 1) / 32) % W = (endPos - 1) / 32 := Nat.mod_eq_of_lt hlastLt
  have hprevEq : (if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) =
      (((endPos - 1) / 32) % W + W - 1) % W := by
    rw [hlastMod]; exact prev_wrap_eq ((endPos - 1) / 32) W hlastLt
  have hk64 : k < 64 := by cases full <;> simp at hk <;> omega
  by_cases hks64 : k + s < 64
  · rw [exl3Window_getLsbD words endPos W full k hk64]
    have hfun := funnel64_holdsStream words N endPos hEven (by omega) hEnd k (by omega)
    rw [funnel64_getLsbD _ _ _ _ hk64] at hfun
    rw [← hprevEq, hlastMod] at hfun
    by_cases h32 : k + (32 - endPos % 32) % 32 < 32
    · simp only [h32, ↓reduceIte] at hfun ⊢; exact hfun
    · have hks64' : k + (32 - endPos % 32) % 32 < 64 := hks64
      simp only [h32, hks64', ↓reduceIte] at hfun ⊢; exact hfun
  · cases full
    · simp at hk; omega
    · rw [exl3Window_getLsbD words endPos W true k hk64]
      have hnot32 : ¬ (k + (32 - endPos % 32) % 32 < 32) := by omega
      have hnot64 : ¬ (k + (32 - endPos % 32) % 32 < 64) := hks64
      simp only [hnot32, hnot64, ↓reduceIte]
      have hEnd32 : endPos + 16 * N - 32 > 0 := by omega
      have hfun2 := funnel64_holdsStream words N (endPos + 16 * N - 32) hEven (by omega) hEnd32 (k - 32) (by omega)
      have hmod32 : (endPos + 16 * N - 32) % 32 = endPos % 32 := by
        have h1 : endPos + 16 * N - 32 = endPos + 32 * (W - 1) := by omega
        rw [h1, Nat.add_mul_mod_self_left]
      have hdiv32 : ((endPos + 16 * N - 32 - 1) / 32) % W =
          (if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) := by
        rw [hprevEq, hlastMod]
        have h1 : endPos + 16 * N - 32 - 1 = (endPos - 1) + 32 * (W - 1) := by omega
        rw [h1, Nat.add_mul_div_left _ _ (by omega)]
        congr 1; omega
      have hpLt : (if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) < W := by
        split <;> omega
      have hthirdEq : (if ((if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) == 0) = true
          then W - 1 else (if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) - 1) =
          ((((endPos + 16 * N - 32 - 1) / 32) % W) + W - 1) % W := by
        rw [hdiv32]
        exact prev_wrap_eq _ W hpLt
      rw [hmod32, funnel64_getLsbD _ _ _ _ (by omega)] at hfun2
      have hk1 : ¬ (k - 32 + (32 - endPos % 32) % 32 < 32) := by omega
      have hk2 : k - 32 + (32 - endPos % 32) % 32 < 64 := by omega
      simp only [hk1, hk2, ↓reduceIte] at hfun2
      rw [← hthirdEq] at hfun2
      have hsub : k - 32 + s - 32 = k + s - 64 := by omega
      rw [hsub] at hfun2
      rw [hfun2]
      have hper : endPos + 16 * N - 32 + 16 * N - 1 - (k - 32) = (endPos + 16 * N - 1 - k) + 16 * N := by omega
      rw [hper, streamBit_add_period]

private theorem mod_add_reduce {x m : Nat} (hx1 : m ≤ x) (hx2 : x < 2 * m) :
    x % m = x - m := by
  have h1 : x = (x - m) + m := by omega
  conv => lhs; rw [h1]
  rw [Nat.add_mod_right]
  exact Nat.mod_eq_of_lt (by omega)

private theorem mod_sub_eq_of_mod_eq {a b d m : Nat} (hm : m > 0) (ha : d ≤ a) (hb : d ≤ b)
    (h : a % m = b % m) : (a - d) % m = (b - d) % m := by
  have h1 : (a - d + d) % m = (b - d + d) % m := by
    rw [Nat.sub_add_cancel ha, Nat.sub_add_cancel hb]; exact h
  rw [Nat.add_mod, Nat.add_mod (b - d)] at h1
  have haLt : (a - d) % m < m := Nat.mod_lt _ hm
  have hbLt : (b - d) % m < m := Nat.mod_lt _ hm
  have hdLt : d % m < m := Nat.mod_lt _ hm
  by_cases hA : (a - d) % m + d % m < m <;> by_cases hB : (b - d) % m + d % m < m
  · rw [Nat.mod_eq_of_lt hA, Nat.mod_eq_of_lt hB] at h1; omega
  · rw [Nat.mod_eq_of_lt hA, mod_add_reduce (x := (b - d) % m + d % m) (by omega) (by omega)] at h1; omega
  · rw [mod_add_reduce (x := (a - d) % m + d % m) (by omega) (by omega), Nat.mod_eq_of_lt hB] at h1; omega
  · rw [mod_add_reduce (x := (a - d) % m + d % m) (by omega) (by omega),
        mod_add_reduce (x := (b - d) % m + d % m) (by omega) (by omega)] at h1; omega

/-- Extracting `width` bits at shift `sh` from any `HoldsStream` recovers `canonicalCW`! -/
theorem holdsStream_extract_canonical {w : Nat} (words : Nat → BitVec 32)
    (N endPos L sh t width : Nat) (v : BitVec w)
    (hN : N ≥ 2)
    (hH : HoldsStream words N endPos L v)
    (hLen : sh + width ≤ L) (_hW : width ≤ 32)
    (hEnd : (endPos + 16 * N - sh) % (16 * N) = bitEnd N t % (16 * N))
    (hEndGe : sh + width ≤ endPos + 16 * N) :
    maskW width ((v >>> sh).truncate 32) = canonicalCW words N t width := by
  apply BitVec.eq_of_getLsbD_eq
  intro k hk
  unfold maskW canonicalCW
  rw [BitVec.getLsbD_and, getLsbD_truncate_eq, BitVec.getLsbD_ushiftRight, mkBV_getLsbD 32 _ _ hk]
  have hmask : (BitVec.ofNat 32 ((1 <<< width) - 1)).getLsbD k = decide (k < width) := by
    rw [BitVec.getLsbD_ofNat]
    simp only [hk, decide_true, Bool.true_and]
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow_sub_one]
  rw [hmask]
  by_cases hkw : k < width
  · simp only [hk, hkw, decide_true, Bool.true_and, Bool.and_true, ↓reduceIte]
    have hcomm : sh + k = k + sh := Nat.add_comm sh k
    rw [hcomm, hH (k + sh) (by omega)]
    rw [← streamBit_mod, ← streamBit_mod words N (bitEnd N t + 16 * N - 1 - k)]
    congr 1
    have h1 : endPos + 16 * N - 1 - (k + sh) = (endPos + 16 * N - sh) - (k + 1) := by omega
    have h2 : bitEnd N t + 16 * N - 1 - k = (bitEnd N t + 16 * N) - (k + 1) := by omega
    rw [h1, h2]
    exact mod_sub_eq_of_mod_eq (by omega) (by omega) (by omega) (by rw [Nat.add_mod_right]; exact hEnd)
  · simp [hkw]

/-- `HoldsStream` composition for two 32-bit words concatenated into a `BitVec 64`. -/
theorem holdsStream_concat64 (words : Nat → BitVec 32) (N endPos Lhi : Nat)
    (lo hi : BitVec 32)
    (hLo : HoldsStream words N endPos 32 lo)
    (hHi : HoldsStream words N (endPos + 16 * N - 32) Lhi hi)
    (hLhi : Lhi ≤ 32) (hEnd : endPos + 16 * N ≥ 64) :
    HoldsStream words N endPos (32 + Lhi) (((hi.setWidth 64) <<< 32) ||| (lo.setWidth 64)) := by
  intro k hk
  have hk64 : k < 64 := by omega
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth, hk64,
             decide_true, Bool.true_and]
  by_cases h32 : k < 32
  · simp only [h32, decide_true, Bool.not_true, Bool.false_and, Bool.false_or]
    exact hLo k h32
  · have hsub : k - 32 < 64 := by omega
    have hlo : lo.getLsbD k = false := BitVec.getLsbD_of_ge lo k (by omega)
    simp only [h32, decide_false, Bool.not_false, Bool.true_and, hsub, decide_true, hlo, Bool.or_false]
    rw [hHi (k - 32) (by omega)]
    have hper : endPos + 16 * N - 32 + 16 * N - 1 - (k - 32) = (endPos + 16 * N - 1 - k) + 16 * N := by omega
    rw [hper, streamBit_add_period]

/-- `HoldsStream` preservation under right shift (used for `prior >>> (32 - W)` in `simd_shuffle_rotate_up`!). -/
theorem holdsStream_ushiftRight {w : Nat} (words : Nat → BitVec 32) (N endPos L sh : Nat)
    (v : BitVec w) (hH : HoldsStream words N endPos L v) (hLe : sh ≤ L) (hEnd : L ≤ endPos + 16 * N) :
    HoldsStream words N (endPos + 16 * N - sh) (L - sh) (v >>> sh) := by
  intro k hk
  rw [BitVec.getLsbD_ushiftRight]
  have hcomm : sh + k = k + sh := Nat.add_comm sh k
  rw [hcomm, hH (k + sh) (by omega)]
  have hper : endPos + 16 * N - sh + 16 * N - 1 - k = (endPos + 16 * N - 1 - (k + sh)) + 16 * N := by omega
  rw [hper, streamBit_add_period]

-- ============================================================================
-- Section 4: Universal Theorems for Host `unpackTile` & `decodeTile` W18
-- ============================================================================

/-- Host `decodeTile` W18 (`expert_trellis.zig:498-510`). -/
def hostDecodeW18 (words : Nat → BitVec 32) (N j : Nat) : BitVec 32 :=
  let W := N / 2
  let endPos := bitEnd N (2 * j + 1)
  let last := (endPos - 1) / 32
  let prev := if last == 0 then W - 1 else last - 1
  let shift := 32 * (last + 1) - endPos
  maskW 18 (naxFunnel (words last) (words prev) shift)

/-- Theorem 2a (Universal over ALL even `N ∈ [24, 64]`, ALL `j < 128`, ALL tile words!):
    Host `decodeTile` W18 extracts the exact canonical 18-bit codeword with `shift < 32`
    and `last, prev < W`. -/
theorem hostDecodeW18_exact (words : Nat → BitVec 32) (N j : Nat)
    (hEven : N % 2 = 0) (hLo : 24 ≤ N) (hHi : N ≤ 64) (hj : j < 128) :
    let W := N / 2
    let endPos := bitEnd N (2 * j + 1)
    let last := (endPos - 1) / 32
    let shift := 32 * (last + 1) - endPos
    last < W ∧ shift < 32 ∧
    hostDecodeW18 words N j = canonicalCW words N (2 * j + 1) 18 := by
  dsimp only [hostDecodeW18]
  let W := N / 2
  let endPos := bitEnd N (2 * j + 1)
  have hEndPos : 0 < endPos ∧ endPos ≤ 16 * N := by
    dsimp only [endPos, bitEnd]
    have h1 : (2 * j + 1 + 1) * N ≥ 2 * 24 := Nat.mul_le_mul (by omega) (by omega)
    have h2 : (2 * j + 1 + 1) * N ≤ 256 * N := Nat.mul_le_mul_right N (by omega)
    omega
  have hlastLt : (endPos - 1) / 32 < W := by omega
  have hshift : 32 * ((endPos - 1) / 32 + 1) - endPos = (32 - endPos % 32) % 32 := by omega
  refine ⟨hlastLt, by omega, ?_⟩
  have hH := naxFunnel_holdsStream words N endPos hEven (by omega) hEndPos.1
  dsimp only at hH
  have hlastMod : ((endPos - 1) / 32) % W = (endPos - 1) / 32 := Nat.mod_eq_of_lt hlastLt
  have hprevEq : (if ((endPos - 1) / 32 == 0) = true then W - 1 else (endPos - 1) / 32 - 1) =
      (((endPos - 1) / 32) % W + W - 1) % W := by
    rw [hlastMod]; exact prev_wrap_eq ((endPos - 1) / 32) W hlastLt
  rw [hshift, hprevEq, ← hlastMod]
  have hExt := holdsStream_extract_canonical words N endPos 32 0 (2 * j + 1) 18
    (naxFunnel (words (((endPos - 1) / 32) % W)) (words ((((endPos - 1) / 32) % W + W - 1) % W))
      ((32 - endPos % 32) % 32))
    (by omega) hH (by omega) (by omega) (by simp [endPos]) (by omega)
  simpa using hExt

/-- Theorem 2b (Host `unpackTile` W16 + Metal `exl3_pair_window` W16/W18 index/shift safety):
    In `exl3_pair_window`, `j1 - j0 ∈ {0, 1}`, `sh < 32`, `fresh + width ≤ 32`, and whenever
    `j1 = j0` the entire `(fresh + width)`-bit span lies inside `words[i1]` (`fresh + width + sh ≤ 32`)! -/
def checkPairWindowMeta (width N : Nat) : Bool :=
  let W := N / 2
  (List.range 128).all fun j =>
    let t0 := 2 * j
    let e0 := bitEnd N t0
    let e1 := bitEnd N (t0 + 1)
    let b0 := e0 + 16 * N - width
    let b2 := e1 + 16 * N
    let j0 := b0 / 32
    let j1 := (b2 - 1) / 32
    let i0 := j0 % W
    let i1 := j1 % W
    let sh := (j1 + 1) * 32 - b2
    let fresh := e1 - e0
    i0 < W && i1 < W && sh < 32 && fresh + width ≤ 32 &&
    ((j1 == j0 && fresh + width + sh ≤ 32) || (j1 == j0 + 1 && i0 == (i1 + W - 1) % W))

theorem exl3_pair_window_verified_all :
    pair1Rates.all (checkPairWindowMeta 16) = true ∧
    pair1W18Rates.all (checkPairWindowMeta 18) = true := by
  decide

-- ============================================================================
-- Section 5: Universal Theorem for `exl3_lane` & `exl3_lane_fc`
--            (INCLUDING Cross-Lane `simd_shuffle_rotate_up`!)
-- ============================================================================

/-- Model of Metal `exl3_lane` (`kernel_source.zig:219-236`) for PAIR1 (`EXL3_LANE_FIRST = 1`). -/
def exl3Lane64 (words : Nat → BitVec 32) (N width lane : Nat) : BitVec 64 :=
  let W := N / 2
  let low := lowBit W
  let sh1 := laneSh N 1
  let endPos := W * lane + W
  let full := decide (sh1 + width > 32 + min low 32)
  if full && decide (W < 32) && decide (sh1 + width ≤ W + 32) then
    let lowBits := (exl3Window words endPos W false).truncate 32
    let priorLane := (lane + 31) % 32
    let priorBits := (exl3Window words (W * priorLane + W) W false).truncate 32
    let hiBits := priorBits >>> (32 - W)
    ((hiBits.setWidth 64) <<< 32) ||| (lowBits.setWidth 64)
  else
    exl3Window words endPos W full

/-- Theorem 3a (Universal over ALL `words : Nat → BitVec 32`!):
    The `simd_shuffle_rotate_up` path of `exl3_lane` and `exl3_lane_fc` holds `32 + W`
    exact contiguous circular stream bits ending at `W * lane + W`, for EVERY lane `lane < 32`
    including the circular wrap at `lane = 0` (reading `prior = lane 31`)! -/
theorem exl3_lane_shuffle_holdsStream (words : Nat → BitVec 32) (N lane : Nat)
    (hEven : N % 2 = 0) (hLo : 24 ≤ N) (hWlt : N / 2 < 32) (hLane : lane < 32) :
    let W := N / 2
    let endPos := W * lane + W
    let lowBits := (exl3Window words endPos W false).truncate 32
    let priorLane := (lane + 31) % 32
    let priorBits := (exl3Window words (W * priorLane + W) W false).truncate 32
    let hiBits := priorBits >>> (32 - W)
    HoldsStream words N endPos (32 + W) (((hiBits.setWidth 64) <<< 32) ||| (lowBits.setWidth 64)) := by
  intro W endPos lowBits priorLane priorBits hiBits
  have hN : N ≥ 4 := by omega
  have hP : 16 * N = 32 * W := by omega
  have hEndLe : endPos ≤ 16 * N := by
    have : W * lane ≤ W * 31 := Nat.mul_le_mul_left W (by omega)
    dsimp only [endPos]; omega
  have hLoW := exl3Window_holdsStream words N endPos false hEven hN (by dsimp only [endPos]; omega) hEndLe
  simp only [Bool.false_eq_true, ↓reduceIte] at hLoW
  have hLo32 : HoldsStream words N endPos 32 lowBits := by
    intro k hk
    have hs : (32 - endPos % 32) % 32 < 32 := Nat.mod_lt _ (by omega)
    dsimp only [lowBits]
    rw [getLsbD_truncate_eq]; simp only [hk, decide_true, Bool.true_and]
    exact hLoW k (by omega)
  have hPriorLt : priorLane < 32 := Nat.mod_lt _ (by omega)
  have hPrLe : W * priorLane + W ≤ 16 * N := by
    have : W * priorLane ≤ W * 31 := Nat.mul_le_mul_left W (by omega)
    omega
  have hPrW := exl3Window_holdsStream words N (W * priorLane + W) false hEven hN (by omega) hPrLe
  simp only [Bool.false_eq_true, ↓reduceIte] at hPrW
  have hPr32 : HoldsStream words N (W * priorLane + W) 32 priorBits := by
    intro k hk
    have hs : (32 - (W * priorLane + W) % 32) % 32 < 32 := Nat.mod_lt _ (by omega)
    dsimp only [priorBits]
    rw [getLsbD_truncate_eq]; simp only [hk, decide_true, Bool.true_and]
    exact hPrW k (by omega)
  have hPrShift : HoldsStream words N (endPos + 16 * N - 32) W hiBits := by
    intro k hk
    have hsh := holdsStream_ushiftRight words N (W * priorLane + W) 32 (32 - W) priorBits
      hPr32 (by omega) (by omega) k (by omega)
    dsimp only [hiBits]
    rw [hsh, ← streamBit_mod, ← streamBit_mod words N (endPos + 16 * N - 32 + 16 * N - 1 - k)]
    congr 1
    by_cases hz : lane = 0
    · subst hz
      have hpl : priorLane = 31 := by decide
      rw [hpl]
      have h1 : W * 31 + W + 16 * N - (32 - W) + 16 * N - 1 - k =
          (W * 0 + W + 16 * N - 32 + 16 * N - 1 - k) + 16 * N := by omega
      rw [h1, Nat.add_mod_right]
    · have hpl : priorLane = lane - 1 := by dsimp only [priorLane]; omega
      rw [hpl]
      have h1 : W * (lane - 1) + W = W * lane := by
        have : W * (lane - 1) + W * 1 = W * (lane - 1 + 1) := (Nat.mul_add W (lane - 1) 1).symm
        rw [Nat.mul_one] at this; rw [this]; congr 1; omega
      have h2 : W * lane + 16 * N - (32 - W) + 16 * N - 1 - k =
          endPos + 16 * N - 32 + 16 * N - 1 - k := by omega
      rw [h1, h2]
  exact holdsStream_concat64 words N endPos W lowBits hiBits hLo32 hPrShift (by omega) (by omega)

/-- Fast decidable metadata verification of `exl3_lane` & `exl3_lane_fc` across ALL 21 PAIR1-W16
    and ALL 11 PAIR1-W18 rates. -/
def checkExl3LaneMeta (width N : Nat) : Bool :=
  let W := N / 2
  let low := lowBit W
  let sh1 := laneSh N 1
  let full := decide (sh1 + width > 32 + min low 32)
  (!full || (W < 32 && sh1 + width ≤ W + 32)) &&
  (List.range 8).all (fun j => laneSh N j < 32) &&
  (List.range 32).all fun lane =>
    let endPos := W * lane + W
    let s := (32 - endPos % 32) % 32
    let avail := if full then 32 + W else 64 - s
    0 < endPos && endPos ≤ 16 * N &&
    ([0, 1, 2, 3]).all fun j =>
      let sh := laneSh N (2 * j + 1)
      sh + width ≤ avail &&
      (endPos + 16 * N - sh) % (16 * N) == bitEnd N (8 * lane + 2 * j + 1) % (16 * N)

/-- Theorem 3b: `exl3_lane` and `exl3_lane_fc` metadata & bit-availability bounds hold
    for ALL 21 PAIR1-W16 and ALL 11 PAIR1-W18 rates (and `laneSh N j < 32` certifies the
    dead-branch property of `exl3_lane_word_impl` in `kernel_source.zig:211`!). -/
theorem exl3_lane_meta_verified_w16_w18 :
    pair1Rates.all (checkExl3LaneMeta 16) = true ∧
    pair1W18Rates.all (checkExl3LaneMeta 18) = true := by
  decide

/-- Theorem 3c (Universal over ALL `words : Nat → BitVec 32`!):
    For EVERY PAIR1-W16 rate (21 rates) and EVERY PAIR1-W18 rate (11 rates),
    for ALL 32 lanes and ALL 4 pairs `j < 4`, `exl3Lane64` extracts the EXACT canonical codeword! -/
theorem exl3_lane_eq_canonical (words : Nat → BitVec 32)
    (N width lane j : Nat)
    (hRate : (width = 16 ∧ N ∈ pair1Rates) ∨ (width = 18 ∧ N ∈ pair1W18Rates))
    (hLane : lane < 32) (hj : j < 4) :
    maskW width (((exl3Lane64 words N width lane) >>> laneSh N (2 * j + 1)).truncate 32) =
      canonicalCW words N (8 * lane + 2 * j + 1) width := by
  have hMeta : checkExl3LaneMeta width N = true := by
    rcases hRate with ⟨rfl, hN⟩ | ⟨rfl, hN⟩
    · exact List.all_eq_true.mp exl3_lane_meta_verified_w16_w18.1 N hN
    · exact List.all_eq_true.mp exl3_lane_meta_verified_w16_w18.2 N hN
  have hProps : N % 2 = 0 ∧ 24 ≤ N ∧ N ≤ 64 ∧ width ≤ 32 := by
    rcases hRate with ⟨rfl, hN⟩ | ⟨rfl, hN⟩
    · have : pair1Rates.all (fun n => n % 2 == 0 && 24 ≤ n && n ≤ 64) = true := by decide
      have h := List.all_eq_true.mp this N hN
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h; omega
    · have : pair1W18Rates.all (fun n => n % 2 == 0 && 24 ≤ n && n ≤ 64) = true := by decide
      have h := List.all_eq_true.mp this N hN
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h; omega
  unfold checkExl3LaneMeta at hMeta
  simp only [Bool.and_eq_true] at hMeta
  rcases hMeta with ⟨⟨hFcSafe, _⟩, hLanes⟩
  have hL := List.all_eq_true.mp hLanes lane (List.mem_range.mpr hLane)
  simp only [Bool.and_eq_true] at hL
  rcases hL with ⟨⟨hEndPos, hEndLe⟩, hJs⟩
  have hJ := List.all_eq_true.mp hJs j (mem_four hj)
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hJ
  rcases hJ with ⟨hAvail, hEndEq⟩
  simp only [decide_eq_true_eq] at hEndPos hEndLe
  unfold exl3Lane64
  dsimp only
  cases hfull : decide (laneSh N 1 + width > 32 + min (lowBit (N / 2)) 32)
  · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have hff : ¬ (laneSh N 1 + width > 32 + min (lowBit (N / 2)) 32) := by
      exact of_decide_eq_false hfull
    simp only [hff, ↓reduceIte] at hAvail
    have hH := exl3Window_holdsStream words N (N / 2 * lane + N / 2) false hProps.1 (by omega) hEndPos hEndLe
    simp only [Bool.false_eq_true, ↓reduceIte] at hH
    exact holdsStream_extract_canonical words N (N / 2 * lane + N / 2)
      (64 - (32 - (N / 2 * lane + N / 2) % 32) % 32)
      (laneSh N (2 * j + 1)) (8 * lane + 2 * j + 1) width _ (by omega) hH hAvail hProps.2.2.2 hEndEq (by omega)
  · simp only [hfull, Bool.not_true, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq] at hFcSafe
    rcases hFcSafe with ⟨hWlt, hShLe⟩
    simp only [hWlt, hShLe, decide_true, Bool.and_true, ↓reduceIte]
    have htt : laneSh N 1 + width > 32 + min (lowBit (N / 2)) 32 := by
      exact of_decide_eq_true hfull
    simp only [htt, ↓reduceIte] at hAvail
    have hH := exl3_lane_shuffle_holdsStream words N lane hProps.1 hProps.2.1 hWlt hLane
    exact holdsStream_extract_canonical words N (N / 2 * lane + N / 2) (32 + N / 2)
      (laneSh N (2 * j + 1)) (8 * lane + 2 * j + 1) width _ (by omega) hH hAvail hProps.2.2.2 hEndEq (by omega)

-- ============================================================================
-- Section 6: Metal `smat_group` (`kernels_source_f16.zig:152-186`) + OPT 1!
-- ============================================================================

/-- OPT 1: Exact 3rd-word predicate for `smat_group` W18 (`kernels_source_f16.zig:156`).
    Current code hardcodes `W != 32u`, issuing a redundant 3rd L1 load + 64-bit shift-OR at `N = 48`! -/
def smatW18OptFull (N : Nat) : Bool :=
  let W := N / 2
  laneSh N 1 + 18 > 32 + min (lowBit W) 32

/-- Theorem 4a (OPT 1 exact classification): Among all 11 PAIR1-W18 rates,
    `full = false` (only 2 word loads!) suffices for `{48, 64}` and is tight! -/
theorem smat_w18_two_word_classification :
    pair1W18Rates.filter (fun N =>
      let W := N / 2
      (List.range 32).all fun g =>
        let s := (32 - ((g + 1) * W) % 32) % 32
        laneSh N 1 + 18 ≤ 64 - s) = [48, 64] ∧
    pair1W18Rates.filter (fun N => !smatW18OptFull N) = [48, 64] := by
  decide

/-- Theorem 4b (OPT 1 — Universal over ALL `words : Nat → BitVec 32`!):
    At `N = 48` (3.0 bpw, `W = 24`), `exl3Window words ((g + 1) * 24) 24 false`
    (NO 3rd word load, NO 64-bit `<< (32 - s)`!) produces BIT-FOR-BIT IDENTICAL
    18-bit codewords for ALL 32 groups `g < 32` and ALL 4 pairs `j < 4`! -/
theorem smat_w18_n48_two_word_exact (words : Nat → BitVec 32)
    (g j : Nat) (hg : g < 32) (hj : j < 4) :
    maskW 18 (((exl3Window words ((g + 1) * 24) 24 false) >>> laneSh 48 (2 * j + 1)).truncate 32) =
      canonicalCW words 48 (8 * g + 2 * j + 1) 18 := by
  have hH := exl3Window_holdsStream words 48 ((g + 1) * 24) false (by omega) (by omega) (by omega) (by omega)
  simp only [Bool.false_eq_true, ↓reduceIte] at hH
  have hCheck : (List.range 32).all (fun g =>
    ([0, 1, 2, 3]).all fun j =>
      let endPos := (g + 1) * 24
      let s := (32 - endPos % 32) % 32
      let sh := laneSh 48 (2 * j + 1)
      sh + 18 ≤ 64 - s &&
      (endPos + 16 * 48 - sh) % (16 * 48) == bitEnd 48 (8 * g + 2 * j + 1) % (16 * 48)) = true := by
    decide
  have hg' := List.all_eq_true.mp hCheck g (List.mem_range.mpr hg)
  have hj' := List.all_eq_true.mp hg' j (mem_four hj)
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hj'
  exact holdsStream_extract_canonical words 48 ((g + 1) * 24) (64 - (32 - (g + 1) * 24 % 32) % 32)
    (laneSh 48 (2 * j + 1)) (8 * g + 2 * j + 1) 18 _ (by omega) hH hj'.1 (by omega) hj'.2 (by omega)

-- ============================================================================
-- Section 7: Metal `nax_wfrag_k` (`kernels_source_f16.zig:408-468`) + OPT 2 & OPT 3!
-- ============================================================================

/-- Target trellis odd-weight index for NAX lane `lane`, quad `h ∈ {0, 1}`, pair `p ∈ {0, 1}`. -/
@[inline] def naxTargetWeight (lane h p : Nat) : Nat :=
  let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
  let b := (lane >>> 3) &&& 1
  16 * group + 8 * h + 2 * b + 4 * p + 1

/-- Theorem 5a (Tightness of ALL `nax_wfrag_k` rate thresholds!):
    1. `last ≥ 1` holds for all 32 lanes iff `N ≥ 38` (tightness of `N >= 38u`, line 451).
    2. `d + 18 ≤ 32` holds for all `b ∈ {0, 1}` iff `N ≤ 56` (tightness of `N >= 58u`, line 409).
    3. `W + d + 18 ≤ 64` holds for all `b ∈ {0, 1}` iff `N ≤ 60` (explains why `N = 62` needs bit 64,
       and proves `N ∈ {58, 60}` do NOT need 64-bit `earlier`/`later`/`top` — OPT 3!).
    4. At `N ∈ {58, 60, 62, 64}`, `s + W + d + 18 ≤ 96` ALWAYS (3 wrapped words suffice!). -/
theorem nax_thresholds_exact :
    pair1Rates.filter (fun N =>
      (List.range 32).all fun lane =>
        let b := (lane >>> 3) &&& 1
        let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
        (group * N + N / 2 + naxEnd N b 5 - 1) / 32 ≥ 1)
      = [38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64] ∧
    pair1W18Rates.filter (fun N => ([0, 1]).all fun b => naxSh N b 1 + 18 ≤ 32)
      = [44, 46, 48, 50, 52, 54, 56] ∧
    pair1W18Rates.filter (fun N => ([0, 1]).all fun b => N / 2 + naxSh N b 1 + 18 ≤ 64)
      = [44, 46, 48, 50, 52, 54, 56, 58, 60] ∧
    ([58, 60, 62, 64]).all (fun N =>
      (List.range 32).all fun lane =>
        let W := N / 2
        let b := (lane >>> 3) &&& 1
        let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
        let endPos := group * N + W + naxEnd N b 5
        let s := (32 - endPos % 32) % 32
        s + W + naxSh N b 1 + 18 ≤ 96) = true := by
  decide

/-- Fast end-position & index/shift correctness check for ALL 5 arms of `nax_wfrag_k`. -/
def checkNaxAllArmsMeta (width N : Nat) : Bool :=
  let W := N / 2
  (List.range 32).all fun lane =>
    let b := (lane >>> 3) &&& 1
    let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
    let endLater := group * N + W + naxEnd N b 5
    let endEarlier := group * N + naxEnd N b 5
    let last := (endLater - 1) / 32
    let s := (32 - endLater % 32) % 32
    let d := naxSh N b 1
    0 < endLater && endLater ≤ 16 * N && last < W && s < 32 &&
    ([0, 1]).all (fun h =>
      ([0, 1]).all fun p =>
        let baseEnd := if h == 0 then endEarlier else endLater
        let sh := if p == 0 then d else 0
        (baseEnd + 16 * N - sh) % (16 * N) == bitEnd N (naxTargetWeight lane h p) % (16 * N)) &&
    (if width == 18 && N ≥ 58 then
       last ≥ 1 && s + W + d + 18 ≤ 96
     else if N == 64 then
       let source0 := (lane &&& 16) + ((lane &&& 7) <<< 1)
       let s64 := 8 - (b <<< 3)
       source0 % 2 == 0 && source0 + 1 < 32 && s64 < 32 && d == 16 &&
       endLater == (source0 + 2) * 32 - s64 && endEarlier == (source0 + 1) * 32 - s64 &&
       d + width ≤ 32
     else if N == 32 then
       let s32 := 4 - (b <<< 2)
       group < 16 && s32 + 16 < 32 && d == 8 &&
       endLater == (group + 1) * 32 - s32 && endEarlier == (group + 1) * 32 - (s32 + 16) &&
       d + width ≤ 32
     else if N == 24 then
       d + width ≤ 32 && W + d + width ≤ 64 - s
     else
       let prev_i := if N ≥ 38 then last - 1 else (if last == 0 then W - 1 else last - 1)
       let p2_i := if prev_i == 0 then W - 1 else prev_i - 1
       let small := s + W < 32
       let hiLast := if small then last else prev_i
       let hiPrev := if small then prev_i else p2_i
       let hiShift := (s + W) % 32
       (!(N ≥ 38) || last ≥ 1) &&
       d + width ≤ 32 &&
       hiLast == ((endEarlier + 16 * N - 1) / 32) % W &&
       hiPrev == (hiLast + W - 1) % W &&
       hiShift == (32 - endEarlier % 32) % 32)

/-- Theorem 5b: ALL 5 PAIR1 arms of `nax_wfrag_k` satisfy exact `HoldsStream` index/shift
    alignment across ALL 21 PAIR1-W16 and ALL 11 PAIR1-W18 rates and ALL 32 lanes! -/
theorem nax_wfrag_k_all_arms_verified :
    pair1Rates.all (checkNaxAllArmsMeta 16) = true ∧
    pair1W18Rates.all (checkNaxAllArmsMeta 18) = true := by
  decide

/-- Theorem 5c (OPT 2 — Universal over ALL `words : Nat → BitVec 32`!):
    Pure 32-bit aligned `uint2` replacement for `nax_wfrag_k` W18 at `N = 64`!
    Eliminates 1 L1 load (aligned `uint2 + uint` vs 3 scalar loads), 1 runtime wrap ternary,
    and 2 64-bit `ulong` registers (`earlier`, `later` -> 4 GPRs saved per tile)! -/
def naxWfragW18N64Opt (words : Nat → BitVec 32) (lane h p : Nat) : BitVec 32 :=
  let source0 := (lane &&& 16) + ((lane &&& 7) <<< 1)
  let prevIdx := (source0 + 31) &&& 31
  let s := 8 - (((lane >>> 3) &&& 1) <<< 3)
  let shift := if p == 0 then s + 16 else s
  let w := if h == 0 then naxFunnel (words source0) (words prevIdx) shift
           else naxFunnel (words (source0 + 1)) (words source0) shift
  maskW 18 w

theorem nax_w18_n64_opt_exact (words : Nat → BitVec 32)
    (lane h p : Nat) (hl : lane < 32) (hh : h < 2) (hp : p < 2) :
    naxWfragW18N64Opt words lane h p = canonicalCW words 64 (naxTargetWeight lane h p) 18 := by
  have hCheck : (List.range 32).all (fun lane =>
    let source0 := (lane &&& 16) + ((lane &&& 7) <<< 1)
    let prevIdx := (source0 + 31) &&& 31
    let s := 8 - (((lane >>> 3) &&& 1) <<< 3)
    source0 % 2 == 0 && source0 + 1 < 32 && prevIdx < 32 && s + 16 < 32 &&
    ([0, 1]).all fun h =>
      ([0, 1]).all fun p =>
        let endPos := bitEnd 64 (naxTargetWeight lane h p)
        let shift := if p == 0 then s + 16 else s
        let wLo := if h == 0 then source0 else source0 + 1
        let wHi := if h == 0 then prevIdx else source0
        0 < endPos &&
        wLo == ((endPos - 1) / 32) % 32 &&
        wHi == (wLo + 32 - 1) % 32 &&
        shift == (32 - endPos % 32) % 32) = true := by
    decide
  have hl' := List.all_eq_true.mp hCheck lane (List.mem_range.mpr hl)
  simp only [Bool.and_eq_true] at hl'
  rcases hl' with ⟨_, hhp⟩
  have hh' := List.all_eq_true.mp hhp h (mem_two hh)
  have hp' := List.all_eq_true.mp hh' p (mem_two hp)
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hp'
  rcases hp' with ⟨⟨⟨hEndPos, hLo⟩, hHi⟩, hSh⟩
  unfold naxWfragW18N64Opt
  let endPos := bitEnd 64 (naxTargetWeight lane h p)
  have hFun := naxFunnel_holdsStream words 64 endPos (by omega) (by omega) hEndPos
  dsimp only at hFun
  have hExt := holdsStream_extract_canonical words 64 endPos 32 0 (naxTargetWeight lane h p) 18
    (naxFunnel (words (((endPos - 1) / 32) % 32)) (words ((((endPos - 1) / 32) % 32 + 32 - 1) % 32))
      ((32 - endPos % 32) % 32))
    (by omega) hFun (by omega) (by omega) (by simp [endPos]) (by omega)
  simp only [BitVec.ushiftRight_zero, BitVec.truncate_eq_setWidth, BitVec.setWidth_eq] at hExt
  rw [← hExt]
  congr 1
  rcases (by omega : h = 0 ∨ h = 1) with rfl | rfl <;> rcases (by omega : p = 0 ∨ p = 1) with rfl | rfl
  · simp only [↓reduceIte, beq_self_eq_true] at hLo hHi hSh ⊢
    rw [← hLo, ← hHi, ← hSh]
  · simp only [↓reduceIte, beq_self_eq_true, Nat.one_ne_zero, beq_iff_eq] at hLo hHi hSh ⊢
    rw [← hLo, ← hHi, ← hSh]
  · simp only [↓reduceIte, beq_self_eq_true, Nat.one_ne_zero, beq_iff_eq] at hLo hHi hSh ⊢
    rw [← hLo, ← hHi, ← hSh]
  · simp only [↓reduceIte, Nat.one_ne_zero, beq_iff_eq] at hLo hHi hSh ⊢
    rw [← hLo, ← hHi, ← hSh]

@[inline] def naxEndLater (N lane : Nat) : Nat :=
  let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
  let b := (lane >>> 3) &&& 1
  group * N + N / 2 + naxEnd N b 5

/-- Theorem 5d (OPT 3 — Universal over ALL `words : Nat → BitVec 32`!):
    Pure 32-bit 2-word funnel replacement for `nax_wfrag_k` W18 at `N ∈ {58, 60}`!
    Eliminates 64-bit `earlier`, `later`, and `top` completely:
      - `(h=1, p=1)`: `w0`
      - `(h=1, p=0)`: `naxFunnel(w0, w1, d)`
      - `(h=0, p=1)`: `naxFunnel(w0, w1, W)`
      - `(h=0, p=0)`: `w1 >>> (W + d - 32)` (single 32-bit shift!) -/
def naxWfragW18Pure32Opt (words : Nat → BitVec 32) (N lane h p : Nat) : BitVec 32 :=
  let W := N / 2
  let b := (lane >>> 3) &&& 1
  let endPos := naxEndLater N lane
  let last := (endPos - 1) / 32
  let s := (32 - endPos % 32) % 32
  let d := naxSh N b 1
  let w0 := naxFunnel (words last) (words (last - 1)) s
  let w1 := naxFunnel (words (last - 1)) (words (if last == 1 then W - 1 else last - 2)) s
  let raw :=
    match h, p with
    | 1, 1 => w0
    | 1, 0 => naxFunnel w0 w1 d
    | 0, 1 => naxFunnel w0 w1 W
    | _, _ => w1 >>> (W + d - 32)
  maskW 18 raw

theorem nax_w18_n58_n60_pure32_exact (words : Nat → BitVec 32)
    (N lane h p : Nat) (hN : N = 58 ∨ N = 60) (hl : lane < 32) (hh : h < 2) (hp : p < 2) :
    naxWfragW18Pure32Opt words N lane h p = canonicalCW words N (naxTargetWeight lane h p) 18 := by
  have hCheck : ([58, 60]).all (fun N =>
    let W := N / 2
    (List.range 32).all fun lane =>
      let b := (lane >>> 3) &&& 1
      let endPos := naxEndLater N lane
      let last := (endPos - 1) / 32
      let d := naxSh N b 1
      0 < endPos && endPos ≤ 16 * N && 1 ≤ last && last < W &&
      d < 32 && W < 32 && 32 ≤ W + d && W + d + 18 ≤ 64 &&
      ([0, 1]).all fun h =>
        ([0, 1]).all fun p =>
          let sh := (if h == 0 then W else 0) + (if p == 0 then d else 0)
          (endPos + 16 * N - sh) % (16 * N) == bitEnd N (naxTargetWeight lane h p) % (16 * N)) = true := by
    decide
  have hNmem : N ∈ [58, 60] := by rcases hN with rfl | rfl <;> simp
  have hEven : N % 2 = 0 := by rcases hN with rfl | rfl <;> decide
  have hNge2 : N ≥ 2 := by rcases hN with rfl | rfl <;> omega
  have hNgt : N > 0 := by omega
  have hN' := List.all_eq_true.mp hCheck N hNmem
  have hl' := List.all_eq_true.mp hN' lane (List.mem_range.mpr hl)
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hl'
  rcases hl' with ⟨⟨⟨⟨⟨⟨⟨⟨hEndPos, hEndLe⟩, hLastGe⟩, hLastLt⟩, hd32⟩, hW32⟩, hWdGe⟩, hWd64⟩, hhp⟩
  have hh' := List.all_eq_true.mp hhp h (mem_two hh)
  have hp' := List.all_eq_true.mp hh' p (mem_two hp)
  simp only [beq_iff_eq] at hp'
  unfold naxWfragW18Pure32Opt
  dsimp only
  have hlastMod : ((naxEndLater N lane - 1) / 32) % (N / 2) = (naxEndLater N lane - 1) / 32 :=
    Nat.mod_eq_of_lt hLastLt
  have hprevEq : ((naxEndLater N lane - 1) / 32 + N / 2 - 1) % (N / 2) =
      (naxEndLater N lane - 1) / 32 - 1 := by
    have : (naxEndLater N lane - 1) / 32 + N / 2 - 1 =
        ((naxEndLater N lane - 1) / 32 - 1) + N / 2 := by omega
    rw [this, Nat.add_mod_right]; exact Nat.mod_eq_of_lt (by omega)
  have hW0 : HoldsStream words N (naxEndLater N lane) 32
      (naxFunnel (words ((naxEndLater N lane - 1) / 32))
        (words ((naxEndLater N lane - 1) / 32 - 1))
        ((32 - naxEndLater N lane % 32) % 32)) := by
    have h := naxFunnel_holdsStream words N (naxEndLater N lane) hEven hNgt hEndPos
    dsimp only at h; rw [hlastMod, hprevEq] at h; exact h
  have hW1 : HoldsStream words N (naxEndLater N lane + 16 * N - 32) 32
      (naxFunnel (words ((naxEndLater N lane - 1) / 32 - 1))
        (words (if (((naxEndLater N lane - 1) / 32 == 1) = true) then N / 2 - 1
                else (naxEndLater N lane - 1) / 32 - 2))
        ((32 - naxEndLater N lane % 32) % 32)) := by
    have h := naxFunnel_holdsStream words N (naxEndLater N lane + 16 * N - 32) hEven hNgt (by omega)
    dsimp only at h
    have hmod32 : (naxEndLater N lane + 16 * N - 32) % 32 = naxEndLater N lane % 32 := by
      have h1 : naxEndLater N lane + 16 * N - 32 = naxEndLater N lane + 32 * (N / 2 - 1) := by omega
      rw [h1, Nat.add_mul_mod_self_left]
    have hdiv32 : ((naxEndLater N lane + 16 * N - 32 - 1) / 32) % (N / 2) =
        (naxEndLater N lane - 1) / 32 - 1 := by
      have h1 : naxEndLater N lane + 16 * N - 32 - 1 =
          (naxEndLater N lane - 1) + 32 * (N / 2 - 1) := by omega
      rw [h1, Nat.add_mul_div_left _ _ (by omega)]
      have h2 : (naxEndLater N lane - 1) / 32 + (N / 2 - 1) =
          ((naxEndLater N lane - 1) / 32 - 1) + N / 2 := by omega
      rw [h2, Nat.add_mod_right]; exact Nat.mod_eq_of_lt (by omega)
    have hthird : (((naxEndLater N lane - 1) / 32 - 1) + N / 2 - 1) % (N / 2) =
        (if (((naxEndLater N lane - 1) / 32 == 1) = true) then N / 2 - 1
         else (naxEndLater N lane - 1) / 32 - 2) := by
      by_cases hl1 : (naxEndLater N lane - 1) / 32 = 1
      · simp [hl1]
      · simp [hl1]
        have h1 : (naxEndLater N lane - 1) / 32 - 1 + N / 2 - 1 =
            ((naxEndLater N lane - 1) / 32 - 2) + N / 2 := by omega
        rw [h1, Nat.add_mod_right]; exact Nat.mod_eq_of_lt (by omega)
    rw [hmod32, hdiv32, hthird] at h
    exact h
  have h64 := holdsStream_concat64 words N (naxEndLater N lane) 32 _ _ hW0 hW1 (by omega) (by omega)
  rcases (by omega : h = 0 ∨ h = 1) with rfl | rfl <;> rcases (by omega : p = 0 ∨ p = 1) with rfl | rfl
  · simp only [↓reduceIte] at hp'
    have hExt := holdsStream_extract_canonical words N (naxEndLater N lane + 16 * N - 32) 32
      (N / 2 + naxSh N (lane >>> 3 &&& 1) 1 - 32) (naxTargetWeight lane 0 0) 18 _ hNge2 hW1
      (by omega) (by omega) ?_ (by omega)
    · simpa [BitVec.truncate_eq_setWidth, BitVec.setWidth_eq] using hExt
    · have h1 : naxEndLater N lane + 16 * N - 32 + 16 * N - (N / 2 + naxSh N (lane >>> 3 &&& 1) 1 - 32) =
          (naxEndLater N lane + 16 * N - (N / 2 + naxSh N (lane >>> 3 &&& 1) 1)) + 16 * N := by omega
      rw [h1, Nat.add_mod_right]; exact hp'
  · simp only [↓reduceIte, Nat.one_ne_zero, Nat.add_zero] at hp'
    have hExt := holdsStream_extract_canonical words N (naxEndLater N lane) 64 (N / 2)
      (naxTargetWeight lane 0 1) 18 _ hNge2 h64 (by omega) (by omega) hp' (by omega)
    simpa [naxFunnel, funnel64] using hExt
  · simp only [↓reduceIte, Nat.one_ne_zero, Nat.zero_add] at hp'
    have hExt := holdsStream_extract_canonical words N (naxEndLater N lane) 64
      (naxSh N (lane >>> 3 &&& 1) 1) (naxTargetWeight lane 1 0) 18 _ hNge2 h64 (by omega) (by omega) hp' (by omega)
    simpa [naxFunnel, funnel64] using hExt
  · simp only [↓reduceIte, Nat.one_ne_zero, Nat.add_zero] at hp'
    have hExt := holdsStream_extract_canonical words N (naxEndLater N lane) 32 0
      (naxTargetWeight lane 1 1) 18 _ hNge2 hW0 (by omega) (by omega) hp' (by omega)
    simpa [BitVec.ushiftRight_zero, BitVec.truncate_eq_setWidth, BitVec.setWidth_eq] using hExt

/-- Theorem 5e (`N = 60` aligned `uint2` coalescing safety for `nax_wfrag_k` W18):
    Since `60 % 4 = 0` (`W = 30` is even), `(prev_i & ~1u) + 1 < 30` ALWAYS (never crosses tile end),
    allowing the same `uint2 + uint` load coalescing as `N ∈ {28, 40, 44, 48, 52, 56}`! -/
theorem nax_w18_n60_uint2_coalesce_safe :
    (List.range 32).all (fun lane =>
      let N := 60
      let W := 30
      let b := (lane >>> 3) &&& 1
      let group := ((lane &&& 16) >>> 1) + (lane &&& 7)
      let endPos := group * N + W + naxEnd N b 5
      let last := (endPos - 1) / 32
      let prev_i := last - 1
      let even := prev_i - prev_i % 2
      let odd := prev_i % 2 == 1
      let third_i := if odd then last else (if prev_i == 0 then W - 1 else prev_i - 1)
      let p2 := if odd then even else third_i
      let pw := if odd then even + 1 else even
      let w_last := if odd then third_i else even + 1
      even % 2 == 0 && even + 1 < W && third_i < W &&
      w_last == last && pw == prev_i && p2 == (if prev_i == 0 then W - 1 else prev_i - 1))
    = true := by
  decide

end Pair1BitExtract
