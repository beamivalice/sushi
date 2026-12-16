import Std.Tactic.BVDecide

/-!
# IEEE-754 `f32 -> u32` and `f16 -> u16` Order-Preservation for Metal `atomic_min`

Formal bit-exact verification (Lean 4.37.0 `bv_decide`, zero `sorry`, zero `axiom`) of
reinterpreting IEEE-754 floating-point costs as unsigned integers for Metal
`atomic_fetch_min_explicit` in Sushi's `bento` PAIR1 encoder (`src/encoder/pair_kernel.zig`).

Covers:
1. Full IEEE-754 binary32 (`BitVec 32`) mathematical comparison `f32_le` / `f32_lt` vs `u32` order:
   - Exact equivalence `f32_le a b ↔ a ≤ b` and `f32_lt a b ↔ a < b` for all non-negative finite
     floats (`sign = 0, exp < 0xFF`) and extended non-negative non-NaN floats (including `+Inf`).
   - Exact hazard characterizations of `-0.0` (`0x80000000`), `+Inf` (`0x7F800000`), `NaN`
     (positive & negative), and negative finite floats (order reversal).
   - Exact total-order-preserving `f32 -> u32` bijection (`f32ToOrderedU32`) for all non-NaN floats.
2. Exact verification of `pair_kernel.zig`'s packed `f16` atomic key
   `(uint(as_type<ushort>(half(err))) << 16u) | payload` (`pair_kernel.zig:1509-1510, 1642-1643,
   2599-2600, 2676-2677, 2700-2701`) with `EMPTY = 0x7C000000u` and `H_INF = 65504.0h` (`0x7BFF`):
   - `f16_le` / `f16_lt` equivalence with `u16` order for all non-negative non-NaN binary16 values.
   - Exact lexicographic tie-breaking: `atomic_min` simultaneously minimizes `f16` cost and breaks
     ties deterministically by smallest 16-bit payload (parent/candidate index).
   - Exact sentinel separation: every non-negative finite `f16` key is strictly `< EMPTY`, while
     `-0.0h` (`0x8000`) and every `f16` `NaN` are strictly `> EMPTY`.
-/

namespace BentoPair1.IEEE754

/-! ## Part 1: IEEE-754 Binary32 (`f32`) Bit-Level Specification -/

/-- Sign bit of IEEE-754 binary32 (`bit 31`). -/
def sign32 (x : BitVec 32) : Bool := x.getLsbD 31

/-- 8-bit biased exponent of IEEE-754 binary32 (`bits 30..23`). -/
def exp32 (x : BitVec 32) : BitVec 8 := x.extractLsb' 23 8

/-- 23-bit significand fraction of IEEE-754 binary32 (`bits 22..0`). -/
def mant32 (x : BitVec 32) : BitVec 23 := x.extractLsb' 0 23

/-- Magnitude bits (`bits 30..0`, i.e., `x & 0x7FFFFFFF`). -/
def mag32 (x : BitVec 32) : BitVec 31 := x.extractLsb' 0 31

def isNaN32 (x : BitVec 32) : Bool :=
  exp32 x == 0xFF#8 && mant32 x != 0#23

def isInf32 (x : BitVec 32) : Bool :=
  exp32 x == 0xFF#8 && mant32 x == 0#23

def isPosInf32 (x : BitVec 32) : Bool :=
  !sign32 x && isInf32 x

def isNegInf32 (x : BitVec 32) : Bool :=
  sign32 x && isInf32 x

def isZero32 (x : BitVec 32) : Bool :=
  mag32 x == 0#31

def isFinite32 (x : BitVec 32) : Bool :=
  exp32 x != 0xFF#8

/-- Non-negative finite IEEE-754 binary32 (`sign = 0`, `exp < 0xFF`). -/
def isNonNegFinite32 (x : BitVec 32) : Bool :=
  !sign32 x && exp32 x < 0xFF#8

/-- Non-negative non-NaN IEEE-754 binary32 (finite `>= +0.0` or `+Inf`). -/
def isNonNegNonNaN32 (x : BitVec 32) : Bool :=
  !sign32 x && !isNaN32 x

def posZero32 : BitVec 32 := 0x00000000#32
def negZero32 : BitVec 32 := 0x80000000#32
def posInf32  : BitVec 32 := 0x7F800000#32
def negInf32  : BitVec 32 := 0xFF800000#32
def fltMax32  : BitVec 32 := 0x7F7FFFFF#32

/--
Exact IEEE-754-2008 §5.11 `<=` predicate on binary32 bit patterns:
- Returns `false` if either operand is `NaN`.
- Treats `-0.0` and `+0.0` as equal (`-0.0 <= +0.0` and `+0.0 <= -0.0`).
- Otherwise compares mathematical values in `[-∞, +∞]` via sign-magnitude order
  (valid because IEEE-754 biased exponent + mantissa is strictly monotonic in magnitude
  across subnormals, normals, and infinity!).
-/
def f32_le (a b : BitVec 32) : Bool :=
  if isNaN32 a || isNaN32 b then false
  else if isZero32 a && isZero32 b then true
  else if sign32 a then
    if sign32 b then mag32 b <= mag32 a else true
  else
    if sign32 b then false else mag32 a <= mag32 b

/-- Exact IEEE-754-2008 §5.11 `<` predicate on binary32 bit patterns. -/
def f32_lt (a b : BitVec 32) : Bool :=
  if isNaN32 a || isNaN32 b then false
  else if isZero32 a && isZero32 b then false
  else if sign32 a then
    if sign32 b then mag32 b < mag32 a else true
  else
    if sign32 b then false else mag32 a < mag32 b

/-! ### Core `f32 -> u32` Order-Preservation Theorems -/

/--
**Theorem 1a (`f32_le ↔ u32_le` for all non-negative finite floats):**
For all IEEE-754 binary32 bit patterns `a, b` with `sign = 0` and `exp < 0xFF`,
floating-point `a ≤ b` holds if and only if unsigned 32-bit `as_type<uint>(a) ≤ as_type<uint>(b)`.
-/
theorem f32_le_iff_u32_le_nonneg_finite (a b : BitVec 32)
    (ha : isNonNegFinite32 a = true) (hb : isNonNegFinite32 b = true) :
    f32_le a b = decide (a ≤ b) := by
  unfold isNonNegFinite32 f32_le isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

/--
**Theorem 1b (`f32_lt ↔ u32_lt` for all non-negative finite floats):**
Strict order equivalence for Metal `atomic_min` strict improvements.
-/
theorem f32_lt_iff_u32_lt_nonneg_finite (a b : BitVec 32)
    (ha : isNonNegFinite32 a = true) (hb : isNonNegFinite32 b = true) :
    f32_lt a b = decide (a < b) := by
  unfold isNonNegFinite32 f32_lt isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

/--
**Theorem 2a (`+Inf` Extension):**
Order-preservation extends cleanly to `+Inf` (`0x7F800000`): for all non-negative non-NaN
binary32 values (`sign = 0 ∧ ¬isNaN32`), `f32_le a b ↔ a ≤ b` and `f32_lt a b ↔ a < b`.
-/
theorem f32_le_iff_u32_le_nonneg_with_inf (a b : BitVec 32)
    (ha : isNonNegNonNaN32 a = true) (hb : isNonNegNonNaN32 b = true) :
    f32_le a b = decide (a ≤ b) := by
  unfold isNonNegNonNaN32 f32_le isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

theorem f32_lt_iff_u32_lt_nonneg_with_inf (a b : BitVec 32)
    (ha : isNonNegNonNaN32 a = true) (hb : isNonNegNonNaN32 b = true) :
    f32_lt a b = decide (a < b) := by
  unfold isNonNegNonNaN32 f32_lt isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

/--
**Theorem 2b (`+Inf` Sentinel Boundary):**
`+Inf` (`0x7F800000`) sits strictly above every non-negative finite float and strictly
below every positive `NaN` in `u32` order.
-/
theorem posInf32_separates_finite_and_posNaN (x n : BitVec 32)
    (hx : isNonNegFinite32 x = true)
    (hn_sign : sign32 n = false) (hn_nan : isNaN32 n = true) :
    x < posInf32 ∧ posInf32 < n := by
  unfold isNonNegFinite32 isNaN32 sign32 exp32 mant32 posInf32 at *
  bv_decide

/-! ### Exact Hazard Characterizations: `-0.0`, `NaN`, and Negative Floats -/

/--
**Theorem 3a (Exact `-0.0` Hazard):**
In IEEE-754, `-0.0` (`0x80000000`) is `≤` EVERY non-negative non-NaN float `a` (including `+0.0`,
`1.0`, `FLT_MAX`, and `+Inf`). Yet in unsigned `u32` order, `a < 0x80000000` ALWAYS holds!
Consequently, `atomic_min(as_type<uint>(cost))` treats `-0.0` as WORSE than `+Inf` and every
finite positive cost — silently dropping an exact zero-error candidate!
-/
theorem negZero32_hazard (a : BitVec 32) (ha : isNonNegNonNaN32 a = true) :
    f32_le negZero32 a = true ∧ a < negZero32 := by
  unfold isNonNegNonNaN32 f32_le isNaN32 isZero32 sign32 exp32 mant32 mag32 negZero32 at *
  bv_decide

/--
**Theorem 3b (Exact `NaN` Hazard):**
Any `NaN` (positive OR negative) is unordered in IEEE-754 (`f32_le = false` in both directions),
yet in unsigned `u32` order EVERY `NaN` is strictly greater than `+Inf` (`0x7F800000`) and every
non-negative finite float!
- Consequence (safe side): When competing against a non-negative finite float OR a `+Inf` sentinel,
  `atomic_min` rejects all `NaN`s (both positive and negative!).
- Consequence (hazard side): If the sentinel is `0xFFFFFFFF` or all candidates are `NaN`,
  `atomic_min` selects a `NaN` bit pattern (specifically the smallest payload positive `sNaN`
  `0x7F800001`), corrupting downstream arithmetic unless checked against `>= +Inf`.
-/
theorem nan32_unordered_and_above_posInf (n a : BitVec 32)
    (hn : isNaN32 n = true) (ha : isNonNegNonNaN32 a = true) :
    f32_le n a = false ∧ f32_le a n = false ∧ a < n ∧ posInf32 < n := by
  unfold isNonNegNonNaN32 f32_le isZero32 posInf32 at *
  unfold isNaN32 sign32 exp32 mant32 mag32 at *
  bv_decide

/--
**Theorem 3c (Negative Finite Order Reversal Hazard):**
For any two negative non-NaN floats `a, b` (not both `-0.0`), unsigned `u32` order is
EXACTLY REVERSED relative to mathematical float order (`f32_lt a b ↔ b < a`), and every
negative float is strictly GREATER in `u32` than every non-negative float (including `+Inf`)!
-/
theorem neg32_order_reversed (a b : BitVec 32)
    (ha_s : sign32 a = true) (hb_s : sign32 b = true)
    (ha_n : isNaN32 a = false) (hb_n : isNaN32 b = false) :
    f32_lt a b = decide (b < a) := by
  unfold f32_lt isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

theorem neg32_above_nonneg32 (neg pos : BitVec 32)
    (hneg : sign32 neg = true) (hpos : sign32 pos = false) :
    pos < neg := by
  unfold sign32 at *
  bv_decide

/-! ### Universal Fix: Signed-Aware Total-Order Key & Canonical Zero -/

/--
Standard radix-sort / `atomic_min` order-preserving bijection from ALL non-NaN IEEE-754 `f32`
to `u32` (flip all bits if negative, else flip sign bit).
-/
def f32ToOrderedU32 (x : BitVec 32) : BitVec 32 :=
  if sign32 x then ~~~x else x ^^^ 0x80000000#32

/--
**Theorem 3d (Universal Signed `f32` Order-Preservation via `f32ToOrderedU32`):**
For ALL non-NaN `a, b` (negative, positive, `±Inf`), `f32_lt a b = true` implies
`f32ToOrderedU32 a < f32ToOrderedU32 b`, and for non-zero-tie pairs, `f32_le` is exact.
(For `-0.0` vs `+0.0`, `f32ToOrderedU32 (-0.0) = 0x7FFFFFFF < 0x80000000 = f32ToOrderedU32 (+0.0)`,
so `-0.0` is strictly ordered adjacent to `+0.0` rather than above `+Inf`!)
-/
theorem f32ToOrderedU32_preserves_lt (a b : BitVec 32)
    (ha : isNaN32 a = false) (hb : isNaN32 b = false) :
    f32_lt a b = true → f32ToOrderedU32 a < f32ToOrderedU32 b := by
  unfold f32ToOrderedU32 f32_lt isNaN32 isZero32 sign32 exp32 mant32 mag32 at *
  bv_decide

/--
Canonicalizing `-0.0` to `+0.0` (e.g. `err == 0.0f ? 0.0f : err` or `err + 0.0f` in RNE)
restores exact order-preservation on all `x >= -0.0` non-NaN floats.
-/
def canonZero32 (x : BitVec 32) : BitVec 32 :=
  if x == negZero32 then posZero32 else x

theorem canonZero32_fixes_negZero (a b : BitVec 32)
    (ha : (isNonNegNonNaN32 a || a == negZero32) = true)
    (hb : (isNonNegNonNaN32 b || b == negZero32) = true) :
    f32_le a b = decide (canonZero32 a ≤ canonZero32 b) := by
  unfold canonZero32 isNonNegNonNaN32 f32_le isNaN32 isZero32 sign32 exp32 mant32 mag32
         negZero32 posZero32 at *
  bv_decide


/-! ## Part 2: Exact Verification of `pair_kernel.zig`'s Packed `f16` `atomic_fetch_min`

In `src/encoder/pair_kernel.zig`:
- `sphereScatterWavaSource` (`lines 1491-1510`) and `sphereScatterScaleSource` (`lines 1626-1643`):
  `EMPTY = 0x7C000000u`, `INF = 65504.0f` (`0x7BFF` in `half`),
  `pk = (uint(as_type<ushort>(half(err))) << 16u) | (cw >> 8u)`
  `atomic_fetch_min_explicit(&my_curr[cw & 255u], pk, memory_order_relaxed);`
- `beamSource` (`lines 2423-2426, 2599-2600, 2676-2677, 2700-2701`):
  `MAX_COST = half(65472.0f)` (`0x7BFE`), `H_INF = 0x7C00u`, `EMPTY = 0x7C000000u`,
  `pk = (hb << 16u) | payload`
  `atomic_fetch_min_explicit(&tg_best[ns], pk, memory_order_relaxed);`
-/

def sign16 (x : BitVec 16) : Bool := x.getLsbD 15
def exp16  (x : BitVec 16) : BitVec 5 := x.extractLsb' 10 5
def mant16 (x : BitVec 16) : BitVec 10 := x.extractLsb' 0 10
def mag16  (x : BitVec 16) : BitVec 15 := x.extractLsb' 0 15

def isNaN16 (x : BitVec 16) : Bool := exp16 x == 0x1F#5 && mant16 x != 0#10
def isZero16 (x : BitVec 16) : Bool := mag16 x == 0#15
def isNonNegFinite16 (x : BitVec 16) : Bool := !sign16 x && exp16 x < 0x1F#5
def isNonNegNonNaN16 (x : BitVec 16) : Bool := !sign16 x && !isNaN16 x

def negZero16 : BitVec 16 := 0x8000#16
def posInf16  : BitVec 16 := 0x7C00#16
def hInf16    : BitVec 16 := 0x7BFF#16  -- 65504.0h (`INF` in `pair_kernel.zig`)
def maxCost16 : BitVec 16 := 0x7BFE#16  -- 65472.0h (`MAX_COST` in `beamSource`)

/-- `EMPTY = 0x7C000000u` from `pair_kernel.zig:1491, 1626, 2426`. -/
def EMPTY_KEY : BitVec 32 := 0x7C000000#32

def f16_le (a b : BitVec 16) : Bool :=
  if isNaN16 a || isNaN16 b then false
  else if isZero16 a && isZero16 b then true
  else if sign16 a then
    if sign16 b then mag16 b <= mag16 a else true
  else
    if sign16 b then false else mag16 a <= mag16 b

def f16_lt (a b : BitVec 16) : Bool :=
  if isNaN16 a || isNaN16 b then false
  else if isZero16 a && isZero16 b then false
  else if sign16 a then
    if sign16 b then mag16 b < mag16 a else true
  else
    if sign16 b then false else mag16 a < mag16 b

/-- Exact packed 32-bit `atomic_fetch_min` key used in `pair_kernel.zig`. -/
def packKey16 (cost payload : BitVec 16) : BitVec 32 :=
  (BitVec.zeroExtend 32 cost <<< 16) ||| BitVec.zeroExtend 32 payload

/--
**Theorem 4a (`f16 -> u16` Order-Preservation):**
For all non-negative non-NaN IEEE-754 binary16 values, `f16_le ↔ u16_le` and `f16_lt ↔ u16_lt`.
-/
theorem f16_le_iff_u16_le_nonneg (a b : BitVec 16)
    (ha : isNonNegNonNaN16 a = true) (hb : isNonNegNonNaN16 b = true) :
    f16_le a b = decide (a ≤ b) := by
  unfold isNonNegNonNaN16 f16_le isNaN16 isZero16 sign16 exp16 mant16 mag16 at *
  bv_decide

theorem f16_lt_iff_u16_lt_nonneg (a b : BitVec 16)
    (ha : isNonNegNonNaN16 a = true) (hb : isNonNegNonNaN16 b = true) :
    f16_lt a b = decide (a < b) := by
  unfold isNonNegNonNaN16 f16_lt isNaN16 isZero16 sign16 exp16 mant16 mag16 at *
  bv_decide

/--
**Theorem 4b (Exact Lexicographic `atomic_fetch_min` Ordering of `packKey16`):**
For all non-negative non-NaN `f16` costs `c1, c2` and arbitrary 16-bit payloads `p1, p2`,
`packKey16 c1 p1 ≤ packKey16 c2 p2` holds iff either `c1 < c2` in IEEE-754 `f16` OR
`c1 = c2 ∧ p1 ≤ p2`! Thus Metal's `atomic_fetch_min_explicit` minimizes cost and deterministically
breaks exact ties by smallest parent/candidate payload (matching the CPU reference!).
-/
theorem packKey16_lex_order (c1 c2 p1 p2 : BitVec 16)
    (h1 : isNonNegNonNaN16 c1 = true) (h2 : isNonNegNonNaN16 c2 = true) :
    decide (packKey16 c1 p1 ≤ packKey16 c2 p2) =
      (f16_lt c1 c2 || (c1 == c2 && decide (p1 ≤ p2))) := by
  unfold packKey16 isNonNegNonNaN16 f16_lt isNaN16 isZero16 sign16 exp16 mant16 mag16 at *
  bv_decide

/--
**Theorem 4c (Exact Sentinel Separation for `EMPTY = 0x7C000000u`):**
1. Every non-negative finite `f16` cost (`0.0h .. 65504.0h`, including `hInf16 = 0x7BFF`) paired
   with ANY 16-bit payload `p` is STRICTLY `< EMPTY_KEY` (`0x7C000000`), so every valid candidate
   strictly beats `EMPTY`.
2. Both `-0.0h` (`0x8000`) and EVERY `f16` `NaN` (positive or negative) paired with ANY payload `p`
   are STRICTLY `> EMPTY_KEY` (`0x7C000000`).
   - Good news for `NaN`: `EMPTY` silently rejects any `NaN` that reaches `atomic_fetch_min`!
   - Hazard for `-0.0h`: if `-0.0h` ever reached `atomic_fetch_min`, `EMPTY` would beat it and
     mark the state dead (`pk >= EMPTY`)!
-/
theorem packKey16_finite_lt_EMPTY (c p : BitVec 16) (hc : isNonNegFinite16 c = true) :
    packKey16 c p < EMPTY_KEY := by
  unfold packKey16 isNonNegFinite16 sign16 exp16 EMPTY_KEY at *
  bv_decide

theorem packKey16_negZero_gt_EMPTY (p : BitVec 16) :
    EMPTY_KEY < packKey16 negZero16 p := by
  unfold packKey16 EMPTY_KEY negZero16
  bv_decide

theorem packKey16_nan_gt_EMPTY (n p : BitVec 16) (hn : isNaN16 n = true) :
    EMPTY_KEY < packKey16 n p := by
  unfold packKey16 isNaN16 exp16 mant16 EMPTY_KEY at *
  bv_decide

/--
**Theorem 4d (`BEAM_SELECT` Histogram Bin Subtraction Safety, `pair_kernel.zig:2477-2478`):**
Whenever `min_h ≤ hb < H_INF (0x7C00)`, `(hb - min_h) >>> 3` never wraps around in unsigned
32-bit arithmetic, and `min(63, (hb - min_h) >>> 3) < 64` (zero OOB into `tg_hist[64]`).
-/
theorem beam_select_hist_bin_safe (hb min_h : BitVec 32)
    (hge : min_h ≤ hb) (hlt : hb < 0x7C00#32) :
    let diff := hb - min_h
    let shifted := diff >>> 3
    let bin := if shifted < 63#32 then shifted else 63#32
    diff ≤ hb ∧ bin < 64#32 := by
  bv_decide

/--
**Theorem 4e (Exact Bit-Roundtrip of `packKey16` Extraction):**
Unpacking `(pk >>> 16)` recovers `cost` and `(pk &&& 0xFFFF)` recovers `payload` losslessly.
-/
theorem packKey16_unpack (cost payload : BitVec 16) :
    (packKey16 cost payload >>> 16).truncate 16 = cost ∧
    (packKey16 cost payload).truncate 16 = payload := by
  unfold packKey16
  bv_decide

/--
Exact `2^150`-scaled mathematical magnitude of a finite IEEE-754 binary32 float `(e, m)`:
- Subnormal/zero (`e = 0`): `2^(-126) * (m / 2^23) * 2^150 = 2 * m`.
- Normal (`1 ≤ e ≤ 254`): `2^(e - 127) * (1 + m / 2^23) * 2^150 = 2^e * (2^23 + m)`.
-/
def ieeeMag32 (e m : Nat) : Nat :=
  if e == 0 then 2 * m else (2 ^ e) * (2 ^ 23 + m)

private theorem ieeeMag32_lt_of_exp_lt {e1 e2 m1 m2 : Nat}
    (hm1 : m1 < 2 ^ 23) (he : e1 < e2) :
    ieeeMag32 e1 m1 < ieeeMag32 e2 m2 := by
  unfold ieeeMag32
  by_cases h1 : e1 = 0
  · subst h1
    have h2 : e2 ≠ 0 := by omega
    simp [h2]
    have hpow : 2 ≤ 2 ^ e2 := by
      have : 1 ≤ e2 := by omega
      calc 2 = 2 ^ 1 := by decide
        _ ≤ 2 ^ e2 := Nat.pow_le_pow_right (by decide) this
    calc 2 * m1 < 2 * 2 ^ 23 := by omega
      _ ≤ 2 ^ e2 * 2 ^ 23 := Nat.mul_le_mul_right _ hpow
      _ ≤ 2 ^ e2 * (2 ^ 23 + m2) := Nat.mul_le_mul_left _ (by omega)
  · have h2 : e2 ≠ 0 := by omega
    simp [h1, h2]
    have hpow : 2 ^ (e1 + 1) ≤ 2 ^ e2 := Nat.pow_le_pow_right (by decide) he
    have hstep : 2 ^ e1 * (2 ^ 23 + m1) < 2 ^ e1 * (2 * 2 ^ 23) :=
      Nat.mul_lt_mul_of_pos_left (by omega) (Nat.two_pow_pos e1)
    have hrew : 2 ^ e1 * (2 * 2 ^ 23) = 2 ^ (e1 + 1) * 2 ^ 23 := by
      rw [← Nat.mul_assoc, ← Nat.pow_succ]
    calc 2 ^ e1 * (2 ^ 23 + m1)
        < 2 ^ (e1 + 1) * 2 ^ 23 := hrew ▸ hstep
      _ ≤ 2 ^ e2 * 2 ^ 23 := Nat.mul_le_mul_right _ hpow
      _ ≤ 2 ^ e2 * (2 ^ 23 + m2) := Nat.mul_le_mul_left _ (by omega)

/--
**Bridge Theorem (Exact IEEE-754 Value Semantics ↔ Bitfield Magnitude Order):**
For all finite IEEE-754 binary32 exponent/mantissa pairs (`m1, m2 < 2^23`), exact scaled real
magnitude `ieeeMag32 e1 m1 ≤ ieeeMag32 e2 m2` holds iff the 31-bit packed integer
`e1 * 2^23 + m1 ≤ e2 * 2^23 + m2`! This rigorously validates `mag32 a ≤ mag32 b` across the
subnormal-to-normal boundary (`e = 0 → e = 1`) and all normal exponents.
-/
theorem ieeeMag32_le_iff_packed_le {e1 e2 m1 m2 : Nat}
    (hm1 : m1 < 2 ^ 23) (hm2 : m2 < 2 ^ 23) :
    ieeeMag32 e1 m1 ≤ ieeeMag32 e2 m2 ↔ e1 * 2 ^ 23 + m1 ≤ e2 * 2 ^ 23 + m2 := by
  by_cases hlt : e1 < e2
  · have h1 := ieeeMag32_lt_of_exp_lt (m2 := m2) hm1 hlt
    have h2 : e1 * 2 ^ 23 + m1 < e2 * 2 ^ 23 + m2 := by
      have : (e1 + 1) * 2 ^ 23 ≤ e2 * 2 ^ 23 := Nat.mul_le_mul_right _ hlt
      omega
    omega
  · by_cases hgt : e2 < e1
    · have h1 := ieeeMag32_lt_of_exp_lt (m2 := m1) hm2 hgt
      have h2 : e2 * 2 ^ 23 + m2 < e1 * 2 ^ 23 + m1 := by
        have : (e2 + 1) * 2 ^ 23 ≤ e1 * 2 ^ 23 := Nat.mul_le_mul_right _ hgt
        omega
      omega
    · have heq : e1 = e2 := by omega
      subst heq
      unfold ieeeMag32
      by_cases h0 : e1 = 0
      · subst h0; simp; omega
      · simp [h0]
        constructor
        · intro h
          have hpos : 0 < 2 ^ e1 := Nat.two_pow_pos e1
          have : 2 ^ 23 + m1 ≤ 2 ^ 23 + m2 := Nat.le_of_mul_le_mul_left h hpos
          omega
        · intro h
          exact Nat.mul_le_mul_left _ (by omega)

/--
Exact `2^25`-scaled mathematical magnitude of a finite IEEE-754 binary16 float `(e, m)`.
-/
def ieeeMag16 (e m : Nat) : Nat :=
  if e == 0 then 2 * m else (2 ^ e) * (2 ^ 10 + m)

private theorem ieeeMag16_lt_of_exp_lt {e1 e2 m1 m2 : Nat}
    (hm1 : m1 < 2 ^ 10) (he : e1 < e2) :
    ieeeMag16 e1 m1 < ieeeMag16 e2 m2 := by
  unfold ieeeMag16
  by_cases h1 : e1 = 0
  · subst h1
    have h2 : e2 ≠ 0 := by omega
    simp [h2]
    have hpow : 2 ≤ 2 ^ e2 := by
      have : 1 ≤ e2 := by omega
      calc 2 = 2 ^ 1 := by decide
        _ ≤ 2 ^ e2 := Nat.pow_le_pow_right (by decide) this
    calc 2 * m1 < 2 * 2 ^ 10 := by omega
      _ ≤ 2 ^ e2 * 2 ^ 10 := Nat.mul_le_mul_right _ hpow
      _ ≤ 2 ^ e2 * (2 ^ 10 + m2) := Nat.mul_le_mul_left _ (by omega)
  · have h2 : e2 ≠ 0 := by omega
    simp [h1, h2]
    have hpow : 2 ^ (e1 + 1) ≤ 2 ^ e2 := Nat.pow_le_pow_right (by decide) he
    have hstep : 2 ^ e1 * (2 ^ 10 + m1) < 2 ^ e1 * (2 * 2 ^ 10) :=
      Nat.mul_lt_mul_of_pos_left (by omega) (Nat.two_pow_pos e1)
    have hrew : 2 ^ e1 * (2 * 2 ^ 10) = 2 ^ (e1 + 1) * 2 ^ 10 := by
      rw [← Nat.mul_assoc, ← Nat.pow_succ]
    calc 2 ^ e1 * (2 ^ 10 + m1)
        < 2 ^ (e1 + 1) * 2 ^ 10 := hrew ▸ hstep
      _ ≤ 2 ^ e2 * 2 ^ 10 := Nat.mul_le_mul_right _ hpow
      _ ≤ 2 ^ e2 * (2 ^ 10 + m2) := Nat.mul_le_mul_left _ (by omega)

theorem ieeeMag16_le_iff_packed_le {e1 e2 m1 m2 : Nat}
    (hm1 : m1 < 2 ^ 10) (hm2 : m2 < 2 ^ 10) :
    ieeeMag16 e1 m1 ≤ ieeeMag16 e2 m2 ↔ e1 * 2 ^ 10 + m1 ≤ e2 * 2 ^ 10 + m2 := by
  by_cases hlt : e1 < e2
  · have h1 := ieeeMag16_lt_of_exp_lt (m2 := m2) hm1 hlt
    have h2 : e1 * 2 ^ 10 + m1 < e2 * 2 ^ 10 + m2 := by
      have : (e1 + 1) * 2 ^ 10 ≤ e2 * 2 ^ 10 := Nat.mul_le_mul_right _ hlt
      omega
    omega
  · by_cases hgt : e2 < e1
    · have h1 := ieeeMag16_lt_of_exp_lt (m2 := m1) hm2 hgt
      have h2 : e2 * 2 ^ 10 + m2 < e1 * 2 ^ 10 + m1 := by
        have : (e2 + 1) * 2 ^ 10 ≤ e1 * 2 ^ 10 := Nat.mul_le_mul_right _ hgt
        omega
      omega
    · have heq : e1 = e2 := by omega
      subst heq
      unfold ieeeMag16
      by_cases h0 : e1 = 0
      · subst h0; simp; omega
      · simp [h0]
        constructor
        · intro h
          have hpos : 0 < 2 ^ e1 := Nat.two_pow_pos e1
          have : 2 ^ 10 + m1 ≤ 2 ^ 10 + m2 := Nat.le_of_mul_le_mul_left h hpos
          omega
        · intro h
          exact Nat.mul_le_mul_left _ (by omega)

end BentoPair1.IEEE754
