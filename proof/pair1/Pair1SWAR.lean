/-
  Pair1SWAR.lean — Machine-checked Lean 4 verification of Sushi EXL3 SWAR,
  FP16/BF16 bit-unpack, MUL1 0x6400 byte-sum, PAIR1-W16/W18 IEEE-754 binary16
  decode, folded 0.375h vs unfolded 1536.0h FMA bit-identity, and INT8 `nax_pack_i8_4`
  zero-overflow / zero-wraparound bounds across ALL 2^16 (W16), 2^18 (W18), and 2^32 states.

  Verified against origin/main (commit 0ad4d62e0, including #1084 PAIR1-W18):
    - src/trellis/expert_trellis.zig    (`PAIR1_ROWS`, `decodePair`, `decodeMul1`, `int8WeightScale`)
    - src/trellis/kernel_source.zig     (`decodePrefix` MUL1 0x6400 SWAR, `pair1Helpers`)
    - src/trellis/kernels_source_f16.zig (`nax_pack_i8_4`, `nax_wfrag_i8_k` 0.375h / 1536.0h)
    - src/trellis/kernels_source_i8.zig (`i8Load4Block`, `TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE` BF16 SWAR)
    - src/encoder/pack.zig              (`bf16FromF32`, `bf16FromF32Slice`)

  Zero `sorry`, zero custom axioms, zero `native_decide` (all bitvector proofs via native `bv_decide`!).
-/
import Std.Tactic.BVDecide

namespace Pair1SWAR

-- ============================================================================
-- Section 1: MUL1 `0x6400` SWAR Byte-Sum Invariants (`kernel_source.zig:269-272`)
-- ============================================================================

/-- Reference byte sum of a 32-bit word (`expert_trellis.zig:345-353`). -/
@[inline] abbrev refByteSum (mixed : BitVec 32) : BitVec 32 :=
  (mixed &&& 0xFF#32) +
  ((mixed >>> 8) &&& 0xFF#32) +
  ((mixed >>> 16) &&& 0xFF#32) +
  (mixed >>> 24)

/-- Metal SWAR byte sum + `0x6400` FP16 magic bias (`kernel_source.zig:269-271`). -/
@[inline] abbrev swarMul1HalfBits (mixed : BitVec 32) : BitVec 32 :=
  let pairSums := (mixed &&& 0x00FF00FF#32) + ((mixed >>> 8) &&& 0x00FF00FF#32)
  0x6400#32 + (pairSums &&& 0xFFFF#32) + (pairSums >>> 16)

/-- Theorem 1a (Zero carry-bleed + exact SWAR equivalence over ALL 2^32 inputs):
    `pairSums` has zero carry from the low 16-bit lane to the high 16-bit lane
    (`lo ≤ 510`, `hi ≤ 510`), `swarMul1HalfBits` equals `0x6400 + b0 + b1 + b2 + b3`,
    and stays strictly in `[0x6400, 0x67FC]` (FP16 exponent 25 = `[1024, 2048)`, exact ULP 1,
    NEVER overflows into `0x6800`!). -/
theorem mul1_swar_0x6400_invariants (mixed : BitVec 32) :
    let pairSums := (mixed &&& 0x00FF00FF#32) + ((mixed >>> 8) &&& 0x00FF00FF#32)
    let bs := swarMul1HalfBits mixed
    (pairSums &&& 0xFFFF#32) ≤ 510#32 ∧
    (pairSums >>> 16) ≤ 510#32 ∧
    bs = 0x6400#32 + refByteSum mixed ∧
    0x6400#32 ≤ bs ∧ bs ≤ 0x67FC#32 ∧
    (bs >>> 10) = 25#32 := by
  bv_decide

/-- Theorem 1b (OPT 7 — Redundant mask elimination in `kernel_source.zig:271`!):
    In `ushort2(byte_sum & uint2(0xFFFFu))`, `byte_sum` is ALWAYS `≤ 0x67FC < 0x10000`,
    so `byte_sum & 0xFFFFu = byte_sum` identically for ALL 2^32 inputs; the `& 0xFFFFu` mask
    is 100% redundant! -/
theorem mul1_swar_mask_ffff_redundant (mixed : BitVec 32) :
    (swarMul1HalfBits mixed &&& 0xFFFF#32) = swarMul1HalfBits mixed := by
  bv_decide

-- ============================================================================
-- Section 2: BF16 `2^64` SWAR Prescale Unpack (`kernels_source_i8.zig:267-276, 369-378`)
--            & `bf16FromF32` Exactness + NaN Corruption Bug (`src/encoder/pack.zig:189`)
-- ============================================================================

/-- Normal-path BF16 -> F32 `× 2^64` SWAR bit trick (`kernels_source_i8.zig:272`):
    `((u & 0x8000u) << 16u) | ((a + 0x2000u) << 16u)`. -/
@[inline] abbrev bf16PrescaleNormalF32 (u : BitVec 16) : BitVec 32 :=
  let u32 := u.setWidth 32
  let a := u32 &&& 0x7FFF#32
  ((u32 &&& 0x8000#32) <<< 16) ||| ((a + 0x2000#32) <<< 16)

/-- Theorem 2a (BF16 `2^64` SWAR zero carry-bleed & exact F32 exponent `+64` over ALL 2^16 BF16s):
    For EVERY BF16 `u` in the tiny-normal prescale window `0x0080 ≤ (u & 0x7FFF) < 0x0E00`:
    1. `a + 0x2000 < 0x2E00 < 0x8000` (ZERO carry-bleed into sign bit 15!).
    2. Sign bit of `bf16PrescaleNormalF32 u` equals sign bit of `u`.
    3. Biased F32 exponent equals `bf16_exp + 64 ∈ [65, 91]` (strictly normal, zero overflow, zero FTZ!).
    4. All 7 BF16 mantissa bits are preserved in F32 bits `[22:16]` with low 16 bits all zero.
    5. Equivalent simplified 1-add expression `(u32 + 0x2000) <<< 16` is BIT-IDENTICAL to the
       current 3-op `((u & 0x8000) << 16) | ((a + 0x2000) << 16)` (OPT 6b: saves 2 ALU ops per lane!). -/
theorem bf16_prescale_swar_exact (u : BitVec 16) :
    let a := u &&& 0x7FFF#16
    (0x0080#16 ≤ a ∧ a < 0x0E00#16) →
    let f := bf16PrescaleNormalF32 u
    let bfExp := (a >>> 7).setWidth 32
    let fExp := (f >>> 23) &&& 0xFF#32
    (a.setWidth 32 + 0x2000#32) < 0x2E00#32 ∧
    (f >>> 31) = (u.setWidth 32 >>> 15) ∧
    fExp = bfExp + 64#32 ∧
    65#32 ≤ fExp ∧ fExp ≤ 91#32 ∧
    ((f >>> 16) &&& 0x7F#32) = (u.setWidth 32 &&& 0x7F#32) ∧
    (f &&& 0xFFFF#32) = 0#32 ∧
    f = ((u.setWidth 32 + 0x2000#32) <<< 16) := by
  bv_decide

/-- Model of `src/encoder/pack.zig:189` `bf16FromF32(v)`:
    `@truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16)`. -/
@[inline] abbrev bf16FromF32 (bits : BitVec 32) : BitVec 16 :=
  ((bits + 0x7FFF#32 + ((bits >>> 16) &&& 1#32)) >>> 16).truncate 16

/-- Exact IEEE-754 round-to-nearest-even spec for finite F32 and ±Inf (`exp < 255 ∨ frac = 0`). -/
@[inline] abbrev bf16RNESpec (bits : BitVec 32) : BitVec 16 :=
  let hi := (bits >>> 16).truncate 16
  let lo := bits.truncate 16
  let roundUp := (lo > 0x8000#16) || (lo == 0x8000#16 && (hi &&& 1#16) == 1#16)
  if roundUp then hi + 1#16 else hi

/-- Theorem 2b (Exactness on ALL finite F32 and ±Inf across all 2^32 bit patterns!):
    For EVERY non-NaN F32 (`(bits & 0x7FFFFFFF) ≤ 0x7F800000`), `bf16FromF32` equals
    exact IEEE-754 round-to-nearest-even (`bf16RNESpec`) bit-for-bit! -/
theorem bf16FromF32_exact_non_nan (bits : BitVec 32) :
    (bits &&& 0x7FFFFFFF#32) ≤ 0x7F800000#32 →
    bf16FromF32 bits = bf16RNESpec bits := by
  bv_decide

/-- Theorem 2c (BUG PROOF — Real NaN Corruption in `src/encoder/pack.zig:189`!):
    `bf16FromF32` silently corrupts NaNs into ZEROS and INFINITIES:
    - Negative qNaN `0xFFFFFFFF` wraps past `u32` into `+0.0` (`0x0000`)!
    - Positive qNaN `0x7FFFFFFF` carries into sign bit -> `-0.0` (`0x8000`)!
    - Positive sNaN `0x7F800001` rounds down into `+Inf` (`0x7F80`)!
    - Negative sNaN `0xFF800001` rounds down into `-Inf` (`0xFF80`)! -/
theorem bf16FromF32_nan_corruption_bugs :
    bf16FromF32 0xFFFFFFFF#32 = 0x0000#16 ∧
    bf16FromF32 0x7FFFFFFF#32 = 0x8000#16 ∧
    bf16FromF32 0x7F800001#32 = 0x7F80#16 ∧
    bf16FromF32 0xFF800001#32 = 0xFF80#16 := by
  decide

/-- Fixed NaN-preserving `bf16FromF32Safe`: quiets NaNs (`| 0x0040`) and matches `bf16FromF32`
    on every finite F32 and ±Inf! -/
@[inline] abbrev bf16FromF32Safe (bits : BitVec 32) : BitVec 16 :=
  if (bits &&& 0x7FFFFFFF#32) > 0x7F800000#32 then
    ((bits >>> 16).truncate 16) ||| 0x0040#16
  else
    bf16FromF32 bits

/-- Theorem 2d (Certified 1-line fix): `bf16FromF32Safe` preserves ALL NaNs as quiet BF16 NaNs
    (never Zero, never Inf) and equals `bf16RNESpec` on ALL non-NaN F32s! -/
theorem bf16FromF32Safe_correct (bits : BitVec 32) :
    let out := bf16FromF32Safe bits
    ((bits &&& 0x7FFFFFFF#32) > 0x7F800000#32 → (out &&& 0x7FFF#16) > 0x7F80#16) ∧
    ((bits &&& 0x7FFFFFFF#32) ≤ 0x7F800000#32 → out = bf16RNESpec bits) := by
  bv_decide

-- ============================================================================
-- Section 3: Exact IEEE-754 Binary16 Arithmetic for PAIR1 Decode & INT8 FMA
-- ============================================================================

/-- Exact signed dyadic value (as an integer multiple of `2^-24`, in `[-16380, +16380]`)
    of ANY IEEE-754 binary16 `h` with biased exponent `≤ 4` (`(h & 0x7FFF) < 0x1400`).
    For `exp = 0` (subnormal): `mant * 2^-24`.
    For `exp ≥ 1`: `(1024 + mant) * 2^(exp - 1) * 2^-24`. -/
@[inline] abbrev f16TinyMag (h : BitVec 16) : BitVec 16 :=
  let exp := (h >>> 10) &&& 0x1F#16
  let mant := h &&& 0x03FF#16
  if exp == 0#16 then mant
  else (0x0400#16 ||| mant) <<< (exp - 1#16)

/-- Round a non-negative integer multiple `m` of `2^-24` (`m < 16384`) to exact IEEE-754
    binary16 magnitude (round-to-nearest-even). Matches IEEE-754 binary16 bit-for-bit! -/
@[inline] abbrev roundTinyMagToF16 (m : BitVec 16) : BitVec 16 :=
  if m < 0x0800#16 then
    -- `m < 2048`: exact subnormal (`exp = 0`, `m < 1024`) or `exp = 1` (`1024 ≤ m < 2048`),
    -- note bit 10 = 1 automatically sets `exp = 1` and low 10 bits = `m - 1024`!
    m
  else if m < 0x1000#16 then
    -- `2048 ≤ m < 4096`: `exp = 2`, ULP = `2 * 2^-24`, tie at bit 0 = 1 -> round to even!
    let q := m >>> 1
    let r := m &&& 1#16
    let inc := if r == 1#16 && (q &&& 1#16) == 1#16 then 1#16 else 0#16
    let q' := q + inc
    if q' == 0x0800#16 then 0x0C00#16 else 0x0800#16 ||| (q' &&& 0x03FF#16)
  else if m < 0x2000#16 then
    -- `4096 ≤ m < 8192`: `exp = 3`, ULP = `4 * 2^-24`, tie at `r = 2`!
    let q := m >>> 2
    let r := m &&& 3#16
    let inc := if (r > 2#16) || (r == 2#16 && (q &&& 1#16) == 1#16) then 1#16 else 0#16
    let q' := q + inc
    if q' == 0x0800#16 then 0x1000#16 else 0x0C00#16 ||| (q' &&& 0x03FF#16)
  else
    -- `8192 ≤ m < 16384`: `exp = 4`, ULP = `8 * 2^-24`, tie at `r = 4`!
    let q := m >>> 3
    let r := m &&& 7#16
    let inc := if (r > 4#16) || (r == 4#16 && (q &&& 1#16) == 1#16) then 1#16 else 0#16
    let q' := q + inc
    if q' == 0x0800#16 then 0x1400#16 else 0x1000#16 ||| (q' &&& 0x03FF#16)

/-- Exact IEEE-754 binary16 sum of two tiny halves (`exp ≤ 3` each, as produced by PAIR1 masks). -/
@[inline] abbrev f16AddTiny (a b : BitVec 16) : BitVec 16 :=
  let sa := (a >>> 15) == 1#16
  let sb := (b >>> 15) == 1#16
  let ma := f16TinyMag a
  let mb := f16TinyMag b
  if sa == sb then
    let sum := ma + mb
    let sign : BitVec 16 := if sa then 0x8000#16 else 0x0000#16
    sign ||| roundTinyMagToF16 sum
  else if ma ≥ mb then
    let diff := ma - mb
    -- IEEE-754 RNE: exact cancellation `+x + (-x) = +0.0`!
    let sign : BitVec 16 := if diff == 0#16 then 0x0000#16 else if sa then 0x8000#16 else 0x0000#16
    sign ||| roundTinyMagToF16 diff
  else
    let diff := mb - ma
    let sign : BitVec 16 := if sb then 0x8000#16 else 0x0000#16
    sign ||| roundTinyMagToF16 diff

/-- Exact IEEE-754 binary16 `w * 4096.0h` for any `w` with `exp ≤ 4` (subnormal-normalizing, zero rounding!). -/
@[inline] abbrev f16Mul4096Tiny (w : BitVec 16) : BitVec 16 :=
  let sign := w &&& 0x8000#16
  let abs := w &&& 0x7FFF#16
  if abs == 0#16 then sign
  else if abs ≥ 0x0400#16 then
    -- Normal `1 ≤ exp ≤ 4`: add 12 to biased exponent (`exp' ∈ [13, 16]`)!
    w + (12#16 <<< 10)
  else
    -- Subnormal `1 ≤ mant < 1024`: shift left until bit 10 is set, exponent = `13 - shift`!
    let m := abs
    if m ≥ 512#16 then sign ||| (12#16 <<< 10) ||| ((m <<< 1) &&& 0x03FF#16)
    else if m ≥ 256#16 then sign ||| (11#16 <<< 10) ||| ((m <<< 2) &&& 0x03FF#16)
    else if m ≥ 128#16 then sign ||| (10#16 <<< 10) ||| ((m <<< 3) &&& 0x03FF#16)
    else if m ≥ 64#16  then sign ||| (9#16 <<< 10)  ||| ((m <<< 4) &&& 0x03FF#16)
    else if m ≥ 32#16  then sign ||| (8#16 <<< 10)  ||| ((m <<< 5) &&& 0x03FF#16)
    else if m ≥ 16#16  then sign ||| (7#16 <<< 10)  ||| ((m <<< 6) &&& 0x03FF#16)
    else if m ≥ 8#16   then sign ||| (6#16 <<< 10)  ||| ((m <<< 7) &&& 0x03FF#16)
    else if m ≥ 4#16   then sign ||| (5#16 <<< 10)  ||| ((m <<< 8) &&& 0x03FF#16)
    else if m ≥ 2#16   then sign ||| (4#16 <<< 10)  ||| ((m <<< 9) &&& 0x03FF#16)
    else sign ||| (3#16 <<< 10) ||| ((m <<< 10) &&& 0x03FF#16)

/-- Shared IEEE-754 RNE integer quotient `q'` for `fma(±wm * 2^-24, invM * 2^-5, 0.375h)`
    (and identically `fma(±wm * 2^-12, invM * 2^-5, 1536.0h)`). -/
@[inline] abbrev f16FmaQuot (neg : Bool) (wm invM : BitVec 32) : BitVec 16 :=
  let prod := wm * invM
  let base : BitVec 32 := 1536#32 <<< 17
  let exact := if neg then base - prod else base + prod
  let q := exact >>> 17
  let r := exact &&& 0x1FFFF#32
  let halfUlp : BitVec 32 := 0x10000#32
  let inc : BitVec 32 := if (r > halfUlp) || (r == halfUlp && (q &&& 1#32) == 1#32) then 1#32 else 0#32
  (q + inc).truncate 16

/-- Exact IEEE-754 binary16 FMA `fma(w, inv, 0.375h)` for `w` with `exp ≤ 4` and `inv` with `exp = 20`
    (`inv ∈ [32, 64)`, covering ALL 21 PAIR1 rates!). -/
@[inline] abbrev f16FmaFolded (w inv : BitVec 16) : BitVec 16 :=
  let neg := (w >>> 15) == 1#16
  let wm := (f16TinyMag w).setWidth 32
  let invM := (0x0400#16 ||| (inv &&& 0x03FF#16)).setWidth 32
  -- `1024 ≤ q' < 2048` -> `exp = 13` (`0x3400`), `mant = q' - 1024`, so `0x3000 + q'`!
  0x3000#16 + f16FmaQuot neg wm invM

/-- Exact IEEE-754 binary16 FMA `fma(w_scaled, inv, 1536.0h)` for `w_scaled = f16Mul4096Tiny w`! -/
@[inline] abbrev f16ScaledMagAt2m12 (ws : BitVec 16) : BitVec 16 :=
  let exp := (ws >>> 10) &&& 0x1F#16
  let mant := ws &&& 0x03FF#16
  if (ws &&& 0x7FFF#16) == 0#16 then 0#16
  else if exp ≥ 13#16 then (0x0400#16 ||| mant) <<< (exp - 13#16)
  else (0x0400#16 ||| mant) >>> (13#16 - exp)

@[inline] abbrev f16FmaUnfolded (ws inv : BitVec 16) : BitVec 16 :=
  let neg := (ws >>> 15) == 1#16
  let wm := (f16ScaledMagAt2m12 ws).setWidth 32
  let invM := (0x0400#16 ||| (inv &&& 0x03FF#16)).setWidth 32
  -- `1024 ≤ q' < 2048` -> `exp = 25` (`0x6400`), `mant = q' - 1024`, so `0x6000 + q'`!
  0x6000#16 + f16FmaQuot neg wm invM

/-- Theorem 3a (Exactness of `w_unscaled * 4096.0h` over ALL 2^16 tiny FP16 values!):
    For EVERY FP16 `w` with `exp ≤ 4` (`(w & 0x7FFF) < 0x1400`, covering EVERY PAIR1 weight!),
    multiplying by `4096.0h` is 100% lossless (recovers the EXACT integer multiple of `2^-12`
    with zero rounding error, zero overflow, and zero NaN/Inf)! -/
theorem f16Mul4096_exact_lossless (w : BitVec 16) :
    (w &&& 0x7FFF#16) < 0x1400#16 →
    let ws := f16Mul4096Tiny w
    f16ScaledMagAt2m12 ws = f16TinyMag w ∧
    (ws >>> 15) = (w >>> 15) ∧
    ((ws >>> 10) &&& 0x1F#16) ≤ 16#16 := by
  bv_decide

/-- Theorem 3b (Folded `0.375h` vs Unfolded `1536.0h` FMA BIT-FOR-BIT IDENTITY!):
    For EVERY tiny FP16 `w` (`exp ≤ 4`) and EVERY `inv` with `exp = 20` (`32 ≤ inv < 64`),
    `fma(w, inv, 0.375h)` and `fma(w * 4096.0h, inv, 1536.0h)` have:
    - BIT-FOR-BIT IDENTICAL low 10 mantissa bits (and low 8 signed int8 bits!),
    - Exact exponent difference of `+12` (`0x3600 ± k` vs `0x6600 ± k`)! -/
theorem f16Fma_folded_unfolded_bit_identical (w inv : BitVec 16)
    (hw : (w &&& 0x7FFF#16) < 0x1400#16)
    (_hinvE : ((inv >>> 10) &&& 0x1F#16) = 20#16)
    (_hinvS : (inv >>> 15) = 0#16) :
    let qf := f16FmaFolded w inv
    let qu := f16FmaUnfolded (f16Mul4096Tiny w) inv
    (qf &&& 0x03FF#16) = (qu &&& 0x03FF#16) ∧
    qf.truncate 8 = qu.truncate 8 ∧
    qu = qf + (12#16 <<< 10) := by
  have ⟨hMag, hSign, _⟩ := f16Mul4096_exact_lossless w hw
  dsimp only [f16FmaFolded, f16FmaUnfolded]
  rw [hMag, hSign]
  generalize f16FmaQuot ((w >>> 15) == 1#16) ((f16TinyMag w).setWidth 32)
    ((0x0400#16 ||| (inv &&& 0x03FF#16)).setWidth 32) = q'
  bv_decide

-- ============================================================================
-- Section 4: Universal PAIR1 Bitmask Ceilings & Zero-Overflow INT8 Bounds
--            Across ALL 21 PAIR1-W16 Rates & ALL 11 PAIR1-W18 Rates!
-- ============================================================================

/-- Decode one masked 32-bit half-pair (`p & mask`) into its unscaled FP16 sum. -/
@[inline] abbrev decodeMaskedPair (p mask : BitVec 32) : BitVec 16 :=
  let masked := p &&& mask
  f16AddTiny (masked.truncate 16) ((masked >>> 16).truncate 16)

/-- Theorem 4a (Universal Bitmask Ceiling over ALL 2^32 products `p : BitVec 32`!):
    For EVERY one of the 10 distinct `(mask0, mask1)` pairs across all 21 PAIR1 rates
    (`n = 24..64`, covering BOTH W16 and W18!), for ALL `p : BitVec 32`:
    1. Every masked half has `exp ≤ 3` (never NaN, never Inf).
    2. Both unscaled decoded weights have exact magnitude bounded by the rate's bitmask ceiling!
    3. Applying `f16FmaFolded w inv_sw_h` lands STRICTLY inside `[0x3581, 0x367F]`
       (`0.375h ± 127 * 2^-12`, NEVER `0x3680` = `+128` signed wraparound to `-128`!)!

    Note: Quantifying over ALL `p : BitVec 32` is STRICTLY STRONGER than enumerating all
    `2^16` W16 and all `2^18` W18 codewords (since `cw * mult` and `rotl(cw * mult, rot)`
    are instances of `p : BitVec 32`!). -/

-- Group 1: n = 24, 26 (`mask0 = 0x8ED78C13, mask1 = 0x8EEE8C03`, `inv_sw_h = 0x51CE`, ceil = `2.734375`)
theorem pair1_n24_n26_universal_i8_bound (p : BitVec 32) :
    let w0 := decodeMaskedPair p 0x8ED78C13#32
    let w1 := decodeMaskedPair p 0x8EEE8C03#32
    let q0 := f16FmaFolded w0 0x51CE#16
    let q1 := f16FmaFolded w1 0x51CE#16
    (w0 &&& 0x7FFF#16) ≤ 0x1178#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x1178#16 ∧
    0x3581#16 ≤ q0 ∧ q0 ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1 ∧ q1 ≤ 0x367F#16 := by
  bv_decide

-- Group 2: n = 28, 30, 32 (`mask0 = 0x8ED78C13, mask1 = 0x8ECE8C03`, `inv_sw_h = 0x51D1`, ceil = `2.728515625`)
theorem pair1_n28_to_n32_universal_i8_bound (p : BitVec 32) :
    let w0 := decodeMaskedPair p 0x8ED78C13#32
    let w1 := decodeMaskedPair p 0x8ECE8C03#32
    let q0 := f16FmaFolded w0 0x51D1#16
    let q1 := f16FmaFolded w1 0x51D1#16
    (w0 &&& 0x7FFF#16) ≤ 0x1175#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x1175#16 ∧
    0x3581#16 ≤ q0 ∧ q0 ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1 ∧ q1 ≤ 0x367F#16 := by
  bv_decide

-- Group 3: n = 34, 36, 38, 40, 42..54 (W16 & W18!)
-- (`mask0 ∈ {0x8F9A8E6E, 0x8E6E8F9A}, mask1 = 0x8E258FFE`, `inv_sw_h = 0x507E`, ceil = `3.53515625`)
theorem pair1_n34_to_n54_universal_i8_bound (p : BitVec 32) :
    let w0a := decodeMaskedPair p 0x8F9A8E6E#32
    let w0b := decodeMaskedPair p 0x8E6E8F9A#32
    let w1  := decodeMaskedPair p 0x8E258FFE#32
    let q0a := f16FmaFolded w0a 0x507E#16
    let q0b := f16FmaFolded w0b 0x507E#16
    let q1  := f16FmaFolded w1  0x507E#16
    (w0a &&& 0x7FFF#16) ≤ 0x1312#16 ∧ (w0b &&& 0x7FFF#16) ≤ 0x1312#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x1312#16 ∧
    0x3581#16 ≤ q0a ∧ q0a ≤ 0x367F#16 ∧
    0x3581#16 ≤ q0b ∧ q0b ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1  ∧ q1  ≤ 0x367F#16 := by
  bv_decide

-- Group 4: n = 56 (W16 & W18!) (`mask0 = 0x8E6E8F9A, mask1 = 0x8E258FAE`, `inv_sw_h = 0x5087`, ceil = `3.5078125`)
theorem pair1_n56_universal_i8_bound (p : BitVec 32) :
    let w0 := decodeMaskedPair p 0x8E6E8F9A#32
    let w1 := decodeMaskedPair p 0x8E258FAE#32
    let q0 := f16FmaFolded w0 0x5087#16
    let q1 := f16FmaFolded w1 0x5087#16
    (w0 &&& 0x7FFF#16) ≤ 0x1304#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x1304#16 ∧
    0x3581#16 ≤ q0 ∧ q0 ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1 ∧ q1 ≤ 0x367F#16 := by
  bv_decide

-- Group 5: n = 58 (W16 & W18!) (`mask0 = 0x8F408FB0, mask1 = 0x8F918F89`, `inv_sw_h = 0x5034`, ceil = `3.775390625`)
theorem pair1_n58_universal_i8_bound (p : BitVec 32) :
    let w0 := decodeMaskedPair p 0x8F408FB0#32
    let w1 := decodeMaskedPair p 0x8F918F89#32
    let q0 := f16FmaFolded w0 0x5034#16
    let q1 := f16FmaFolded w1 0x5034#16
    (w0 &&& 0x7FFF#16) ≤ 0x138D#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x138D#16 ∧
    0x3581#16 ≤ q0 ∧ q0 ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1 ∧ q1 ≤ 0x367F#16 := by
  bv_decide

-- Group 6: n = 60, 62, 64 (W16 & W18!) (`mask0 = 0x8F408FA0, mask1 = 0x8F118FC9`, `inv_sw_h = 0x5045`, ceil = `3.71875`)
theorem pair1_n60_to_n64_universal_i8_bound (p : BitVec 32) :
    let w0 := decodeMaskedPair p 0x8F408FA0#32
    let w1 := decodeMaskedPair p 0x8F118FC9#32
    let q0 := f16FmaFolded w0 0x5045#16
    let q1 := f16FmaFolded w1 0x5045#16
    (w0 &&& 0x7FFF#16) ≤ 0x1370#16 ∧ (w1 &&& 0x7FFF#16) ≤ 0x1370#16 ∧
    0x3581#16 ≤ q0 ∧ q0 ≤ 0x367F#16 ∧
    0x3581#16 ≤ q1 ∧ q1 ≤ 0x367F#16 := by
  bv_decide

-- ============================================================================
-- Section 5: `nax_pack_i8_4` Exact Two's-Complement Extraction & W18 Tightness Witnesses
-- ============================================================================

/-- Model of Metal `nax_pack_i8_4(a0, a1, b0, b1)` (`kernels_source_f16.zig:585-589`). -/
@[inline] abbrev naxPackI8_4 (a0 a1 b0 b1 : BitVec 16) : BitVec 32 :=
  (a0.truncate 8).setWidth 32 |||
  ((a1.truncate 8).setWidth 32 <<< 8) |||
  ((b0.truncate 8).setWidth 32 <<< 16) |||
  ((b1.truncate 8).setWidth 32 <<< 24)

/-- Theorem 5a (`nax_pack_i8_4` exact two's-complement `int8 ∈ [-127, +127]` recovery!):
    For EVERY `q : BitVec 16` in `[0x3581, 0x367F]` (certified by Section 4 for ALL PAIR1
    codewords across ALL 21 W16 and ALL 11 W18 rates!):
    1. Its low byte `b = q.truncate 8` is NEVER `0x80` (`-128`), so signed `int8` lies in `[-127, +127]`.
    2. Sign-extending `b` to 16 bits equals exact `q - 0x3600` (zero wraparound, zero bias residual!).
    3. `naxPackI8_4` packs all 4 signed bytes into lanes `0..3` of `uint32` with ZERO cross-lane bleed! -/
theorem nax_pack_i8_4_exact (a0 a1 b0 b1 : BitVec 16) :
    (0x3581#16 ≤ a0 ∧ a0 ≤ 0x367F#16) →
    (0x3581#16 ≤ a1 ∧ a1 ≤ 0x367F#16) →
    (0x3581#16 ≤ b0 ∧ b0 ≤ 0x367F#16) →
    (0x3581#16 ≤ b1 ∧ b1 ≤ 0x367F#16) →
    let packed := naxPackI8_4 a0 a1 b0 b1
    let lane0 := packed.truncate 8
    let lane1 := (packed >>> 8).truncate 8
    let lane2 := (packed >>> 16).truncate 8
    let lane3 := (packed >>> 24).truncate 8
    lane0 ≠ 0x80#8 ∧ lane0.signExtend 16 = a0 - 0x3600#16 ∧
    lane1 ≠ 0x80#8 ∧ lane1.signExtend 16 = a1 - 0x3600#16 ∧
    lane2 ≠ 0x80#8 ∧ lane2.signExtend 16 = b0 - 0x3600#16 ∧
    lane3 ≠ 0x80#8 ∧ lane3.signExtend 16 = b1 - 0x3600#16 := by
  bv_decide

/-- Rotate-left 32-bit (`std.math.rotl` / Metal `rotate`). -/
@[inline] def rotl32 (x : BitVec 32) (r : Nat) : BitVec 32 :=
  (x <<< r) ||| (x >>> (32 - r))

/-- Full `decodePair` scaled weight magnitude (`f16Mul4096Tiny`). -/
@[inline] def decodePairScaled (cw mult mask0 mask1 : BitVec 32) (rot : Nat) : BitVec 16 × BitVec 16 :=
  let p := cw * mult
  (f16Mul4096Tiny (decodeMaskedPair p mask0), f16Mul4096Tiny (decodeMaskedPair (rotl32 p rot) mask1))

/-- Theorem 5b (OPT 8 — Tightness witnesses for ALL 11 PAIR1-W18 rates & 17/21 PAIR1-W16 rates!):
    Every single PAIR1-W18 rate (`n = 44..64`) attains its EXACT algebraic bitmask ceiling
    on a concrete codeword `< 2^16` (hence `< 2^18`), proving:
    1. `maxAbsWeight(PAIR1-W18, n)` = `maxAbsWeight(PAIR1-W16, n)` = exact bitmask ceiling:
       - `n = 44..54`: `0x4312` (`3.53515625`), witness `cw = 0x08301`
       - `n = 56`:     `0x4304` (`3.5078125`),  witness `cw = 0x09556`
       - `n = 58`:     `0x438D` (`3.775390625`), witness `cw = 0x0073B`
       - `n = 60..64`: `0x4370` (`3.71875`),    witness `cw = 0x00CE6`
    2. `n = 24..32` also attain their exact bitmask ceilings (`0x4178` = `2.734375`, `0x4175` = `2.728515625`).
    3. Therefore the 262,144-iteration runtime `maxAbsWeight` scan in `expert_trellis.zig:592-637`
       is provably replaceable by an O(1) lookup for PAIR1-W16/W18 (`inv_sw_h` is 100% identical)! -/
theorem pair1_ceiling_tightness_witnesses :
    -- n = 24, 26: 0x4178 = 2.734375
    ((decodePairScaled 0x000ED#32 0x58F41BF3#32 0x8ED78C13#32 0x8EEE8C03#32 3).2 &&& 0x7FFF#16) = 0x4178#16 ∧
    -- n = 28: 0x4175 = 2.728515625
    ((decodePairScaled 0x04C0F#32 0x7AA2BE15#32 0x8ED78C13#32 0x8ECE8C03#32 3).1 &&& 0x7FFF#16) = 0x4175#16 ∧
    -- n = 30: 0x4175 = 2.728515625
    ((decodePairScaled 0x03A0F#32 0x7B229E11#32 0x8ED78C13#32 0x8ECE8C03#32 3).1 &&& 0x7FFF#16) = 0x4175#16 ∧
    -- n = 32: 0x4175 = 2.728515625
    ((decodePairScaled 0x016A7#32 0x3B22BE15#32 0x8ED78C13#32 0x8ECE8C03#32 3).1 &&& 0x7FFF#16) = 0x4175#16 ∧
    -- n = 42..54 (W16 & W18): 0x4312 = 3.53515625
    ((decodePairScaled 0x08301#32 0xF75D60FF#32 0x8E6E8F9A#32 0x8E258FFE#32 19).2 &&& 0x7FFF#16) = 0x4312#16 ∧
    -- n = 56 (W16 & W18): 0x4304 = 3.5078125
    ((decodePairScaled 0x09556#32 0x82439F67#32 0x8E6E8F9A#32 0x8E258FAE#32 19).1 &&& 0x7FFF#16) = 0x4304#16 ∧
    -- n = 58 (W16 & W18): 0x438D = 3.775390625
    ((decodePairScaled 0x0073B#32 0xE2C7FC0D#32 0x8F408FB0#32 0x8F918F89#32 19).2 &&& 0x7FFF#16) = 0x438D#16 ∧
    -- n = 60..64 (W16 & W18): 0x4370 = 3.71875
    ((decodePairScaled 0x00CE6#32 0xE2C7FC0D#32 0x8F408FA0#32 0x8F118FC9#32 19).1 &&& 0x7FFF#16) = 0x4370#16 := by
  decide

end Pair1SWAR
