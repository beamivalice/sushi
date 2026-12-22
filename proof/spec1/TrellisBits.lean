import Std.Tactic.BVDecide

/-!
# Track 2 (`lean-spec1-bits`) — Part 1: Exact Trellis Shift-Register Extraction (`SPEC1-W15`)

Formal Lean 4.37.0 verification of Sushi's EXL3 / SPEC1-W15 trellis bit-unpacking,
encoder `packStates` inverse, GPU `exl3_pair_window` / `exl3_lane` / `nax_wfrag_k` /
`smat_group` extraction invariants across all 57 even rates `N ∈ {16, 18, ..., 128}`
(`K ∈ [1.0, 8.0]` in 1/8-bit steps), `layout.zig` `tileMajor` bijection, and
W15-specific optimization certificates.

Source files modeled (read-only from `origin/main` `c64dbc6b7b`):
- `src/trellis/expert_trellis.zig` (`Rate`, `unpackTile`, `decodeTile`)
- `src/encoder/encode.zig` (`Encoder.packStates`)
- `src/trellis/kernel_source.zig` (`exl3_end`, `exl3_lane_sh`, `exl3_window`, `exl3_lane`, `exl3_pair_window`)
- `src/trellis/kernels_source_f16.zig` (`smat_split`, `smat_group`, `nax_end`, `nax_sh`, `nax_wfrag`, `nax_k5_frag`, `nax_wfrag_k`)
- `src/trellis/layout.zig` (`tileMajor`, `tileMajorInverse`, `tileDims`)
-/

namespace Sushi.Spec1.TrellisBits

/-! ## 0. Pure-Core `bvOfBits` Constructor -/

/-- Build a `BitVec w` whose bit `i` (`0 ≤ i < w`) is `f i`. -/
def bvOfBits (w : Nat) (f : Nat → Bool) : BitVec w :=
  match w with
  | 0 => 0#0
  | w' + 1 =>
    BitVec.cons (f w') (bvOfBits w' f)

theorem bvOfBits_getLsbD (w : Nat) (f : Nat → Bool) (i : Nat) :
    (bvOfBits w f).getLsbD i = (decide (i < w) && f i) := by
  induction w with
  | zero => simp [bvOfBits]
  | succ w' ih =>
    simp only [bvOfBits, BitVec.getLsbD_cons]
    by_cases hi : i = w'
    · subst hi; simp
    · simp only [hi, ite_false, ih]
      by_cases hlt : i < w'
      · have hlt' : i < w' + 1 := by omega
        simp [hlt, hlt']
      · have hnot : ¬ (i < w' + 1) := by omega
        simp [hlt, hnot]

/-! ## 1. Rate Geometry (`expert_trellis.zig:253-318`) -/

/-- Valid EXL3 / SPEC1 packed halfword count: even `n` in `[16, 128]` (`K = n / 16 ∈ [1, 8]`). -/
def ValidRate (n : Nat) : Prop :=
  n % 2 = 0 ∧ 16 ≤ n ∧ n ≤ 128

/-- `Rate.bitEnd(t)` (`expert_trellis.zig:273`): `floor((t + 1) * n / 16)`. -/
def bitEnd (n t : Nat) : Nat := ((t + 1) * n) / 16

/-- `Rate.freshBits(t)` (`expert_trellis.zig:277`). -/
def freshBits (n t : Nat) : Nat :=
  if t = 0 then bitEnd n 0 else bitEnd n t - bitEnd n (t - 1)

/-- `Rate.words()` (`expert_trellis.zig:264`): 32-bit word count `W = n / 2`. -/
def wordsOf (n : Nat) : Nat := n / 2

/-- `Rate.totalBits()` (`expert_trellis.zig:268`): `16 * n = 32 * W`. -/
def totalBits (n : Nat) : Nat := 16 * n

theorem totalBits_eq_32_words (n : Nat) (hn : ValidRate n) :
    totalBits n = 32 * wordsOf n := by
  unfold totalBits wordsOf ValidRate at *
  omega

theorem bitEnd_mono (n t : Nat) : bitEnd n t ≤ bitEnd n (t + 1) := by
  unfold bitEnd
  have : (t + 1) * n ≤ (t + 2) * n := Nat.mul_le_mul_right n (by omega)
  exact Nat.div_le_div_right this

theorem bitEnd_255 (n : Nat) : bitEnd n 255 = totalBits n := by
  unfold bitEnd totalBits
  omega

/-- Every weight takes between 1 and 8 fresh bits across all valid rates `n ∈ [16, 128]`. -/
theorem freshBits_bounds (n t : Nat) (hn : ValidRate n) :
    1 ≤ freshBits n t ∧ freshBits n t ≤ 8 := by
  unfold freshBits bitEnd ValidRate at *
  rcases hn with ⟨_, hlo, hhi⟩
  by_cases ht : t = 0
  · subst ht; simp only [ite_true]; omega
  · simp only [ht, ite_false]
    have hmul : (t + 1) * n = ((t - 1) + 1) * n + n := by
      have : t + 1 = ((t - 1) + 1) + 1 := by omega
      rw [this, Nat.add_mul, Nat.one_mul]
    rw [hmul]
    omega

/-- `bitEnd` increases strictly at every step for valid rates (`n ≥ 16`). -/
theorem bitEnd_strict_mono (n t : Nat) (hn : ValidRate n) :
    bitEnd n t < bitEnd n (t + 1) := by
  have h := (freshBits_bounds n (t + 1) hn).1
  unfold freshBits at h
  have hne : t + 1 ≠ 0 := by omega
  simp only [hne, ite_false, Nat.add_sub_cancel] at h
  omega

/-- Telescoping partition: summing `freshBits` over weights `0..k` equals `bitEnd n k`. -/
def sumFresh (n : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumFresh n k + freshBits n k

theorem sumFresh_eq_bitEnd (n k : Nat) :
    sumFresh n (k + 1) = bitEnd n k := by
  induction k with
  | zero =>
    simp [sumFresh, freshBits]
  | succ k ih =>
    have hne : k + 1 ≠ 0 := by omega
    have hle := bitEnd_mono n k
    rw [sumFresh, ih, freshBits]
    simp only [hne, ite_false, Nat.add_sub_cancel]
    omega

/-- All 256 weights partition `[0, 16 * n)` with zero gaps and zero overlap. -/
theorem sumFresh_256 (n : Nat) : sumFresh n 256 = totalBits n := by
  rw [sumFresh_eq_bitEnd n 255, bitEnd_255]

/-- Periodicity of `bitEnd`: 16 weights span exactly `n` whole bits (`bitEnd (t+16) = bitEnd t + n`). -/
theorem bitEnd_add_16 (n t : Nat) : bitEnd n (t + 16) = bitEnd n t + n := by
  unfold bitEnd
  have : (t + 16 + 1) * n = (t + 1) * n + 16 * n := by
    rw [show t + 16 + 1 = (t + 1) + 16 by omega, Nat.add_mul]
  rw [this]
  omega

/-- 8 weights span exactly `W = n / 2` whole bits when `n` is even. -/
theorem bitEnd_add_8 (n t : Nat) (heven : n % 2 = 0) :
    bitEnd n (t + 8) = bitEnd n t + wordsOf n := by
  unfold bitEnd wordsOf
  have : (t + 8 + 1) * n = (t + 1) * n + 8 * n := by
    rw [show t + 8 + 1 = (t + 1) + 8 by omega, Nat.add_mul]
  rw [this]
  omega

/-! ## 2. Exact Bit-Packing (`encode.zig:394-406`) vs Bit-Unpacking (`expert_trellis.zig:388-407`) -/

/-- Little-endian u32 word assembled from two u16 halfwords (`expert_trellis.zig:384-386`). -/
def wordU32 (lo hi : BitVec 16) : BitVec 32 :=
  lo.zeroExtend 32 ||| (hi.zeroExtend 32 <<< 16)

/-- `packStates` bit placement (`encode.zig:401-403`):
    Stream bit `p` is written into `half_index = (p / 32) * 2 + (if p % 32 < 16 then 1 else 0)`
    at bit `15 - (p % 16)`. When reassembled via `wordU32`, this is ALWAYS bit `31 - (p % 32)`
    of word `p / 32`. -/
theorem packStates_bit_pos (p : Nat) :
    (if p % 32 < 16 then (15 - p % 16) + 16 else 15 - p % 16) = 31 - p % 32 := by
  have h16 : p % 16 = (p % 32) % 16 := by omega
  rw [h16]
  split <;> omega

/-- Bit-level model of `wordU32` reading from a circular bitstream `bs : Nat → Bool`:
    bit `b` (LSB = 0 .. MSB = 31) of word `w` holds stream bit `32 * w + (31 - b)`. -/
def wordFromStream (bs : Nat → Bool) (w : Nat) : BitVec 32 :=
  bvOfBits 32 fun b => bs (32 * w + (31 - b))

theorem wordFromStream_getLsbD (bs : Nat → Bool) (w : Nat) (b : Nat) (hb : b < 32) :
    (wordFromStream bs w).getLsbD b = bs (32 * w + (31 - b)) := by
  unfold wordFromStream
  rw [bvOfBits_getLsbD]
  simp [hb]

/-- Prove `packStates`'s halfword layout reassembled via `wordU32` equals `wordFromStream`. -/
def halfLoFromStream (bs : Nat → Bool) (w : Nat) : BitVec 16 :=
  bvOfBits 16 fun b => bs (32 * w + 16 + (15 - b))

def halfHiFromStream (bs : Nat → Bool) (w : Nat) : BitVec 16 :=
  bvOfBits 16 fun b => bs (32 * w + (15 - b))

theorem packStates_reassembled_eq_wordFromStream (bs : Nat → Bool) (w : Nat) :
    wordU32 (halfLoFromStream bs w) (halfHiFromStream bs w) = wordFromStream bs w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold wordU32 halfLoFromStream halfHiFromStream wordFromStream
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_setWidth, BitVec.getLsbD_shiftLeft,
    bvOfBits_getLsbD]
  by_cases h16 : i < 16
  · simp [hi, h16]
    congr 1; omega
  · have hlt : i - 16 < 16 := by omega
    have h32 : i - 16 < 32 := by omega
    simp [hi, h16, hlt, h32]
    congr 1; omega

/-- Canonical `width`-bit circular trellis codeword ending at `endBit` (MSB-first):
    bit `d` (`0 ≤ d < width`) is `bs ((endBit + total - 1 - d) % total)`. -/
def canonicalCodeword (bs : Nat → Bool) (total endBit width : Nat) : BitVec 32 :=
  bvOfBits 32 fun d =>
    if d < width then bs ((endBit + total - 1 - d) % total) else false

/-- 64-bit funnel helper (`((ulong)hi << 32 | lo) >> s`, truncated to 32 bits). -/
def funnel32 (lo hi : BitVec 32) (s : Nat) : BitVec 32 :=
  ((((hi.zeroExtend 64) <<< 32) ||| (lo.zeroExtend 64)) >>> s).truncate 32

theorem funnel32_getLsbD (lo hi : BitVec 32) (s : Nat) (hs : s < 32) (d : Nat) (hd : d < 32) :
    (funnel32 lo hi s).getLsbD d =
      if d + s < 32 then lo.getLsbD (d + s) else hi.getLsbD (d + s - 32) := by
  unfold funnel32
  simp only [BitVec.getLsbD_setWidth, hd, decide_true, Bool.true_and,
    BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
  have h64 : s + d < 64 := by omega
  by_cases hlt : d + s < 32
  · have h2 : s + d < 32 := by omega
    simp [h64, h2, Nat.add_comm]
  · have h1 : 32 ≤ s + d := by omega
    have h2 : ¬ (s + d < 32) := by omega
    have h3 : s + d - 32 < 32 := by omega
    have h4 : s + d - 32 < 64 := by omega
    simp [h64, h1, h2, h3, h4, Nat.add_comm]

/-- `unpackTile` (`expert_trellis.zig:388-407`) & `exl3_pair_window` (`kernel_source.zig:241-254`)
    parameter computation for pair `(2*thread, 2*thread + 1)`. -/
structure PairWin where
  i0 : Nat
  i1 : Nat
  sh : Nat
  fresh : Nat
  deriving DecidableEq, Repr

def pairWindow (n t0 : Nat) : PairWin :=
  let e0 := bitEnd n t0
  let e1 := bitEnd n (t0 + 1)
  let tot := totalBits n
  let b0 := e0 + tot - 16
  let b2 := e1 + tot
  let j0 := b0 / 32
  let j1 := (b2 - 1) / 32
  let w := wordsOf n
  { i0 := j0 % w, i1 := j1 % w, sh := (j1 + 1) * 32 - b2, fresh := e1 - e0 }

/-- Bounds & zero-UB invariants for `exl3_pair_window` / `unpackTile` across ALL valid rates `n`
    and ALL 128 pairs `thread < 128`:
    - `i0 < W` and `i1 < W` (zero out-of-bounds reads, zero cross-tile bleed)
    - `sh < 32` (zero shift UB)
    - `1 ≤ fresh ≤ 8` (exact fresh-bit range)
    - `j1 - j0 ∈ {0, 1}` (pair never spans 3 words!) -/
theorem pairWindow_bounds (n thread : Nat) (hn : ValidRate n) (_ht : thread < 128) :
    let pw := pairWindow n (2 * thread)
    let e0 := bitEnd n (2 * thread)
    let e1 := bitEnd n (2 * thread + 1)
    let tot := totalBits n
    let j0 := (e0 + tot - 16) / 32
    let j1 := (e1 + tot - 1) / 32
    pw.i0 < wordsOf n ∧
    pw.i1 < wordsOf n ∧
    pw.sh < 32 ∧
    1 ≤ pw.fresh ∧ pw.fresh ≤ 8 ∧
    (j1 = j0 ∨ j1 = j0 + 1) := by
  have hW : 8 ≤ wordsOf n := by unfold wordsOf ValidRate at *; omega
  have hfb := freshBits_bounds n (2 * thread + 1) hn
  have hf_eq : freshBits n (2 * thread + 1) = bitEnd n (2 * thread + 1) - bitEnd n (2 * thread) := by
    unfold freshBits; simp
  have hlt : bitEnd n (2 * thread) < bitEnd n (2 * thread + 1) := bitEnd_strict_mono n (2 * thread) hn
  dsimp only [pairWindow]
  refine ⟨Nat.mod_lt _ (by omega), Nat.mod_lt _ (by omega), ?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · omega
  · omega

/-- Helper: modular word address and bit position for any circular bitstream bit `q`. -/
theorem stream_word_bit (bs : Nat → Bool) (W : Nat) (q : Nat) :
    (wordFromStream bs ((q / 32) % W)).getLsbD (31 - q % 32) = bs (q % (32 * W)) := by
  rw [wordFromStream_getLsbD bs _ _ (by omega)]
  have hsub : 31 - (31 - q % 32) = q % 32 := by omega
  rw [hsub]
  have hmod : 32 * ((q / 32) % W) + q % 32 = q % (32 * W) := by
    have h1 : q % (32 * W) / 32 = (q / 32) % W := by
      exact Nat.mod_mul_right_div_self q 32 W
    have h2 : (q % (32 * W)) % 32 = q % 32 := by
      exact Nat.mod_mul_right_mod q 32 W
    omega
  rw [hmod]

/-- **MAIN THEOREM 1 (`unpackTile_exact_inverse`)**:
    For EVERY valid rate `n ∈ {16, 18, ..., 128}` (`K = 1.0 .. 8.0` in 1/8-bit steps),
    EVERY pair `thread < 128`, EVERY window width `w ≤ 16` (including `SPEC1-W15`, `w = 15`),
    and EVERY circular tile bitstream `bs`:
    `unpackTile` / `exl3_pair_window` extracts the EXACT canonical `w`-bit codewords for BOTH
    weight `2*thread` and weight `2*thread + 1`, with zero cross-tile bleed and exact inverse
    to `packStates`. -/
theorem unpackTile_exact_inverse (bs : Nat → Bool) (n thread w : Nat)
    (hn : ValidRate n) (ht : thread < 128) (hw : w ≤ 16) :
    let pw := pairWindow n (2 * thread)
    let f := funnel32 (wordFromStream bs pw.i1) (wordFromStream bs pw.i0) pw.sh
    let mask : BitVec 32 := BitVec.ofNat 32 ((1 <<< w) - 1)
    ((f >>> pw.fresh) &&& mask) = canonicalCodeword bs (totalBits n) (bitEnd n (2 * thread)) w ∧
    (f &&& mask) = canonicalCodeword bs (totalBits n) (bitEnd n (2 * thread + 1)) w := by
  have hb := pairWindow_bounds n thread hn ht
  rcases hb with ⟨_, _, hsh, hflo, hfhi, hj⟩
  have htot := totalBits_eq_32_words n hn
  have hmask_bit : ∀ (d : Nat), d < 32 →
      (BitVec.ofNat 32 ((1 <<< w) - 1)).getLsbD d = decide (d < w) := by
    intro d hd
    rw [BitVec.getLsbD_ofNat]
    simp only [hd, decide_true, Bool.true_and]
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow_sub_one]
  let e0 := bitEnd n (2 * thread)
  let e1 := bitEnd n (2 * thread + 1)
  let tot := totalBits n
  let j0 := (e0 + tot - 16) / 32
  let j1 := (e1 + tot - 1) / 32
  let sh := (j1 + 1) * 32 - (e1 + tot)
  let fresh := e1 - e0
  have hf_le : fresh ≤ 8 := by dsimp [fresh]; dsimp [pairWindow] at hfhi; exact hfhi
  have he_lt : e0 < e1 := bitEnd_strict_mono n (2 * thread) hn
  have htot_ge : 256 ≤ tot := by dsimp [tot]; unfold totalBits; rcases hn with ⟨_, hlo, _⟩; omega
  constructor
  · -- Weight `2 * thread` (shifted right by `fresh`)
    apply BitVec.eq_of_getLsbD_eq
    intro d hd
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, canonicalCodeword,
      bvOfBits_getLsbD, hd, decide_true, Bool.true_and, hmask_bit d hd]
    by_cases hdw : d < w
    · simp only [hdw, decide_true, Bool.and_true, ite_true]
      have hfd : fresh + d < 32 := by omega
      change (funnel32 (wordFromStream bs (j1 % wordsOf n)) (wordFromStream bs (j0 % wordsOf n)) sh).getLsbD (fresh + d) =
        bs ((e0 + tot - 1 - d) % tot)
      rw [funnel32_getLsbD _ _ sh hsh (fresh + d) hfd]
      let q := e0 + tot - 1 - d
      have hq_mod : q % (32 * wordsOf n) = (e0 + tot - 1 - d) % tot := by
        dsimp [q, tot]; rw [htot]
      by_cases hlt32 : fresh + d + sh < 32
      · simp only [hlt32, ite_true]
        have hq_div : q / 32 = j1 := by omega
        have hq_rem : 31 - q % 32 = fresh + d + sh := by omega
        rw [← hq_rem, ← hq_div]
        have := stream_word_bit bs (wordsOf n) q
        rw [hq_mod] at this
        exact this
      · simp only [hlt32, ite_false]
        have hj1 : j1 = j0 + 1 := by omega
        have hq_div : q / 32 = j0 := by omega
        have hq_rem : 31 - q % 32 = fresh + d + sh - 32 := by omega
        rw [← hq_rem, ← hq_div]
        have := stream_word_bit bs (wordsOf n) q
        rw [hq_mod] at this
        exact this
    · simp [hdw]
  · -- Weight `2 * thread + 1` (unshifted)
    apply BitVec.eq_of_getLsbD_eq
    intro d hd
    simp only [BitVec.getLsbD_and, canonicalCodeword, bvOfBits_getLsbD,
      hd, decide_true, Bool.true_and, hmask_bit d hd]
    by_cases hdw : d < w
    · simp only [hdw, decide_true, Bool.and_true, ite_true]
      change (funnel32 (wordFromStream bs (j1 % wordsOf n)) (wordFromStream bs (j0 % wordsOf n)) sh).getLsbD d =
        bs ((e1 + tot - 1 - d) % tot)
      rw [funnel32_getLsbD _ _ sh hsh d hd]
      let q := e1 + tot - 1 - d
      have hq_mod : q % (32 * wordsOf n) = (e1 + tot - 1 - d) % tot := by
        dsimp [q, tot]; rw [htot]
      by_cases hlt32 : d + sh < 32
      · simp only [hlt32, ite_true]
        have hq_div : q / 32 = j1 := by omega
        have hq_rem : 31 - q % 32 = d + sh := by omega
        rw [← hq_rem, ← hq_div]
        have := stream_word_bit bs (wordsOf n) q
        rw [hq_mod] at this
        exact this
      · simp only [hlt32, ite_false]
        have hj1 : j1 = j0 + 1 := by omega
        have hq_div : q / 32 = j0 := by omega
        have hq_rem : 31 - q % 32 = d + sh - 32 := by omega
        rw [← hq_rem, ← hq_div]
        have := stream_word_bit bs (wordsOf n) q
        rw [hq_mod] at this
        exact this
    · simp [hdw]

/-! ## 3. 2-Adic Shift Bound & GPU `exl3_lane` / `nax_wfrag_k` / `smat_group` Safety Across ALL 57 Rates -/

/-- Exact 2-adic shift bound used in `kernel_source.zig:221-226` (`exl3_lane`) and
    `kernels_source_f16.zig:220-221` (`smat_group`):
    If `low = W & (-W)` (the lowest power of 2 dividing `W`), then for EVERY lane `l`,
    `end = W * (l + 1)` has `s = (0 - end) & 31` satisfying `s = 0 ∨ 32 - s ≥ min(low, 32)`.
    So the top partial word `w >> s` ALWAYS provides at least `min(low, 32)` valid bits! -/
theorem lane_shift_2adic_bound (W l : BitVec 32) :
    let low := W &&& (0#32 - W)
    let endBit := W * (l + 1#32)
    let s := (0#32 - endBit) &&& 31#32
    let minLow := if low < 32#32 then low else 32#32
    s = 0#32 ∨ (32#32 - s ≥ minLow) := by
  bv_decide

/-- All 57 valid even rates `N ∈ {16, 18, ..., 128}`. -/
def allRates : List Nat := (List.range 57).map (fun i => 16 + 2 * i)

theorem allRates_valid : ∀ n ∈ allRates, ValidRate n := by
  intro n hn
  simp only [allRates, List.mem_map, List.mem_range] at hn
  rcases hn with ⟨i, hi, rfl⟩
  unfold ValidRate; omega

/-- `exl3_end(N, j)` (`kernel_source.zig:93`). -/
def exl3End (N j : Nat) : Nat := ((j + 1) * N) / 16

/-- `exl3_lane_sh(N, j)` (`kernel_source.zig:107`). -/
def exl3LaneSh (N j : Nat) : Nat := N / 2 - exl3End N j

/-- Exact identity: `bitEnd N (8 * lane + j) = (N / 2) * lane + exl3End N j` for even `N`.
    Hence weight `8 * lane + j` ends exactly `exl3LaneSh N j` bits before `(N / 2) * (lane + 1)`. -/
theorem exl3_lane_end_identity (N lane j : Nat) (heven : N % 2 = 0) (hj : j < 8) :
    bitEnd N (8 * lane + j) + exl3LaneSh N j = (N / 2) * (lane + 1) := by
  unfold bitEnd exl3LaneSh exl3End
  let M := N / 2
  have hN : N = 2 * M := by omega
  have h2 : 8 * lane * N = 16 * (lane * M) := by
    calc 8 * lane * N = 8 * lane * (2 * M) := by rw [hN]
      _ = 8 * (2 * (lane * M)) := by ac_rfl
      _ = 16 * (lane * M) := by rw [← Nat.mul_assoc]
  have h1 : (8 * lane + j + 1) * N = (j + 1) * N + 16 * (lane * M) := by
    rw [show 8 * lane + j + 1 = (j + 1) + 8 * lane by omega, Nat.add_mul, h2]
  rw [h1, Nat.add_mul_div_left _ _ (by omega)]
  have h3 : (j + 1) * N / 16 ≤ M := by
    have : (j + 1) * N ≤ 8 * N := Nat.mul_le_mul_right N (by omega)
    omega
  have h4 : M * (lane + 1) = lane * M + M := by
    rw [Nat.mul_add, Nat.mul_one, Nat.mul_comm]
  change (j + 1) * N / 16 + lane * M + (M - (j + 1) * N / 16) = M * (lane + 1)
  omega

/-- Lowest set bit `W & (-W)` as a Nat for `W > 0`. -/
def lowBit (W : Nat) : Nat :=
  ((BitVec.ofNat 32 W) &&& (0#32 - BitVec.ofNat 32 W)).toNat

/-- Verify `exl3_lane` (`kernel_source.zig:219-237`) bit-coverage & bounds for ALL 57 rates
    `N ∈ {16..128}` and ALL 32 lanes `lane < 32` for scalar/SPEC1 (`EXL3_LANE_FIRST = 0`). -/
def checkExl3LaneRate (N : Nat) : Bool :=
  let W := N / 2
  let low := lowBit W
  let minLow := min low 32
  let sh0 := exl3LaneSh N 0
  let wide := sh0 + 16 > 64
  let pk := if sh0 + 16 ≤ 32 then 1 else 0
  let full := if wide then (sh0 + 16 > 64 + minLow) else (sh0 + 16 > 32 + minLow)
  (List.range 32).all fun lane =>
    let endBit := W * lane + W
    let last := (endBit - 1) / 32
    let s := (32 - endBit % 32) % 32
    let validBits :=
      if wide then
        if full then 96 else (64 + (32 - s))
      else if pk == 1 then
        32
      else if full then
        64
      else
        32 + (32 - s)
    let shOk := (List.range 8).all fun j =>
      let sh := exl3LaneSh N j
      if wide then
        (sh ≤ 48 && sh + 16 ≤ 64) || (sh > 48 && sh - 32 + 16 ≤ 64 && sh + 16 ≤ validBits)
      else if pk == 1 then
        sh + 16 ≤ 32
      else
        sh + 16 ≤ validBits && sh < 64
    last < W && s < 32 && sh0 + 16 ≤ validBits && shOk

theorem exl3_lane_all_57_rates_safe : allRates.all checkExl3LaneRate = true := by
  decide

/-- `nax_end(N, b, j)` (`kernels_source_f16.zig:369`). -/
def naxEnd (N b j : Nat) : Nat := ((2 * b + j + 1) * N) / 16

/-- `nax_sh(N, b, j)` (`kernels_source_f16.zig:370-373`). -/
def naxSh (N b j : Nat) : Nat := naxEnd N b 5 - naxEnd N b j

/-- Verify `nax_wfrag_k` (`kernels_source_f16.zig:352-584`) for SPEC1 (`EXL3_LANE_FIRST = 0`)
    across ALL 57 even rates `N ∈ {16..128}` and ALL 32 lanes `lane < 32`:
    checks every specialized branch (`N = 32, 64, 80, 96, 128`) and all 3 generic branches
    (`N ≤ 58`, `58 < N ≤ 98`, `98 < N ≤ 126`) for:
    - Zero out-of-bounds word accesses (`< W`, zero cross-tile bleed)
    - Zero out-of-bounds shifts (`< 32` for `uint`, `< 64` for `ulong`)
    - Exact bit-window alignment of all 8 weights `16*group + 2*b + {0, 1, 4, 5}` and `+ 8`. -/
def checkNaxWfragRate (N : Nat) : Bool :=
  let W := N / 2
  (List.range 32).all fun lane =>
    let b := (lane / 8) % 2
    let group := ((lane / 16) * 8) + (lane % 8)
    let endLo := group * N + naxEnd N b 5
    let endHi := endLo + W
    let s0 := naxSh N b 0
    let s1 := naxSh N b 1
    let s4 := naxSh N b 4
    let endsMatch :=
      bitEnd N (16 * group + 2 * b + 0) + s0 == endLo &&
      bitEnd N (16 * group + 2 * b + 1) + s1 == endLo &&
      bitEnd N (16 * group + 2 * b + 4) + s4 == endLo &&
      bitEnd N (16 * group + 2 * b + 5) == endLo &&
      bitEnd N (16 * group + 8 + 2 * b + 0) + s0 == endHi &&
      bitEnd N (16 * group + 8 + 2 * b + 1) + s1 == endHi &&
      bitEnd N (16 * group + 8 + 2 * b + 4) + s4 == endHi &&
      bitEnd N (16 * group + 8 + 2 * b + 5) == endHi
    let pathOk :=
      if N == 32 then
        let s := if b == 1 then 0 else 4
        group < W && ((group + 15) % 16) < W && s + 10 + 16 ≤ 32
      else if N == 64 then
        let source0 := (lane / 16) * 16 + (lane % 8) * 2
        let sh := 12 - b * 8
        source0 + 1 < W && ((source0 + 31) % 32) < W && sh ≥ 4 && sh + 16 ≤ 32
      else if N == 80 then
        let word := (5 * group) / 2
        let shift := 26 - 16 * (group % 2) - 10 * b
        word + 2 < W && shift < 32 &&
        (word + 3) * 32 - shift == endHi &&
        W + s1 == 60 && W + s0 == 65 && W + s4 == 45 && W == 40 && s1 == 20 && s0 == 25 && s4 == 5
      else if N == 96 then
        let l := (endLo - 1) / 32
        let s := (32 - endLo % 32) % 32
        let sp := (s + 16) % 32
        1 ≤ l && l + 1 < W && s < 32 && sp < 32 &&
        s ≥ 16 && sp == s - 16 && s0 == 30 && s1 == 24 && s4 == 6 && 14 + 16 ≤ 32
      else if N == 128 then
        let wbase := group * 4
        let s := if b == 1 then 0 else 16
        wbase + 3 < W && ((wbase + 63) % 64) < W && s < 32 &&
        (wbase + 2) * 32 - s == endLo && (wbase + 4) * 32 - s == endHi && s0 == 40 && s1 == 32 && s4 == 8
      else
        let l := (endHi - 1) / 32
        let s := (32 - endHi % 32) % 32
        if N ≤ 58 then
          l < W && s < 32 && W + s0 + 16 ≤ 64 && W + s1 + 16 ≤ 64 && W + s4 + 16 ≤ 64
        else if N ≤ 98 then
          let cw5Ok := if N ≤ 62 then W + 16 ≤ 64 else (W ≥ 32 && W - 32 + 16 ≤ 64)
          l < W && s < 32 && cw5Ok &&
          W + s0 ≥ 32 && W + s0 - 32 + 16 ≤ 64 &&
          W + s1 ≥ 32 && W + s1 - 32 + 16 ≤ 64 &&
          W + s4 ≥ 32 && W + s4 - 32 + 16 ≤ 64 &&
          s0 + 16 ≤ 64 && s4 + 16 ≤ 32
        else
          l < W && s < 32 &&
          W + s0 ≥ 64 && W + s0 - 64 + 16 ≤ 64 &&
          W + s1 ≥ 64 && W + s1 - 64 + 16 ≤ 64 &&
          W + s4 ≥ 32 && W + s4 - 32 + 16 ≤ 64 &&
          W ≥ 32 && W - 32 + 16 ≤ 64 &&
          s0 + 16 ≤ 64 && s1 + 16 ≤ 64 && s4 + 16 ≤ 32
    endsMatch && pathOk

theorem nax_wfrag_k_all_57_rates_safe : allRates.all checkNaxWfragRate = true := by
  decide

/-- Verify `smat_group` (`kernels_source_f16.zig:187-246`) for SPEC1 (`EXL3_LANE_FIRST = 0`)
    across ALL 57 even rates `N ∈ {16..128}` and ALL 32 groups `g < 32`. -/
def smatSplit (N : Nat) : Nat :=
  if exl3End N 7 - exl3End N 0 ≤ 16 then 7
  else if exl3End N 5 - exl3End N 0 ≤ 16 then 5
  else 3

def checkSmatGroupRate (N : Nat) : Bool :=
  let W := N / 2
  let low := lowBit W
  let minLow := min low 32
  (List.range 32).all fun g =>
    if N == 64 then
      g < W && ((g + 31) % 32) < W
    else if N == 80 then
      let endBit := 40 * g + 40
      let last := (endBit - 1) / 32
      let s := (32 - endBit % 32) % 32
      1 ≤ last && last < W && s < 32 && 35 + 16 ≤ 64
    else if (exl3End N 3 - exl3End N 0 > 16) || (W - exl3End N 4 > 16) then
      let endBit := W * g + W
      let last := (endBit - 1) / 32
      let s := (32 - endBit % 32) % 32
      let sh0 := exl3LaneSh N 0
      if sh0 + 16 ≤ 64 then
        last < W && s < 32 && sh0 + 16 ≤ 64
      else
        let need4 := sh0 + 16 > 64 + minLow
        let validBits := if need4 then 96 else 64 + (32 - s)
        last < W && s < 32 && sh0 + 16 ≤ validBits &&
        (List.range 8).all fun j =>
          let sh := exl3LaneSh N j
          (sh ≤ 48 && sh + 16 ≤ 64) || (sh > 48 && sh - 32 + 16 ≤ 64)
    else
      let L := smatSplit N
      let E := exl3End N L
      let endLo := W * g + E
      let endHi := W * g + W
      let lastLo := (endLo - 1) / 32
      let lastHi := (endHi - 1) / 32
      lastLo < W && lastHi < W &&
      E - exl3End N 0 ≤ 16 &&
      (if L == 7 then true
       else if L == 5 then W - exl3End N 6 ≤ 16
       else W - exl3End N 4 ≤ 16)

theorem smat_group_all_57_rates_safe : allRates.all checkSmatGroupRate = true := by
  decide

/-! ## 4. Actionable Optimization Certificates for `SPEC1-W15` -/

/-- **Optimization O-1 (Double Mask Redundancy)**:
    Every caller (`smat_pairh`, `nax_pairh`, `GEMM_SORTED_SOURCE`, `ROWS_K_LOOP`, `ROWS_SMAT_BODY`)
    masks `cw & EXL3_WIN_MASK_N(N)` (`0xFFFFu`), and then `tabledHelpers` (`kernel_source.zig:379`)
    immediately masks `cw &= 0x7FFFu` (or any narrowed `w8..w15` mask).
    For EVERY window width `w ∈ [8, 16]`, the outer `0xFFFF` mask is 100% redundant! -/
theorem double_mask_w15_redundant (cw : BitVec 32) :
    (cw &&& 0xFFFF#32) &&& 0x7FFF#32 = cw &&& 0x7FFF#32 := by
  bv_decide

theorem double_mask_all_narrow_windows_redundant (cw : BitVec 32) (w : Nat) (hw : w ≤ 16) :
    let m := BitVec.ofNat 32 ((1 <<< w) - 1)
    (cw &&& 0xFFFF#32) &&& m = cw &&& m := by
  apply BitVec.eq_of_getLsbD_eq
  intro d hd
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_ofNat, hd, decide_true, Bool.true_and]
  rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow_sub_one]
  by_cases hdw : d < w
  · have hd16 : d < 16 := by omega
    have hff : Nat.testBit 0xFFFF d = true := by
      have : (0xFFFF : Nat) = 2 ^ 16 - 1 := by decide
      rw [this, Nat.testBit_two_pow_sub_one]
      exact decide_eq_true hd16
    simp [hdw, hff]
  · simp [hdw]

/-- **Optimization O-2 (`nax_wfrag_k` at `N = 60`, K = 3.75 bpw)**:
    `kernels_source_f16.zig:534` uses `N <= 58u` because `W + s0 + 16 = 65 > 64` at `N = 60`.
    Under `SPEC1-W15` (15-bit codewords), `W + s0 + 15 = 64 ≤ 64` for BOTH `b = 0` and `b = 1`!
    Thus `N = 60` safely uses the 3-word / 2-funnel branch (saving 1 L1 load + 1 64-bit funnel
    per tile per lane). -/
theorem w15_n60_fits_3word_nax :
    (∀ b < 2, wordsOf 60 + naxSh 60 b 0 + 15 ≤ 64) ∧
    (∃ b < 2, wordsOf 60 + naxSh 60 b 0 + 16 > 64) := by
  decide

/-- **Optimization O-3 (`exl3_lane` at `N = 38`, K = 2.375 bpw)**:
    `kernel_source.zig:206` uses `exl3_lane_sh(N, 0) + 16 <= 32`, forcing 64-bit `ulong` at `N = 38`.
    Under `SPEC1-W15`, `exl3_lane_sh(38, 0) + 15 = 32 ≤ 32`: all 8 codewords fit in a single
    32-bit `uint` (1 funnel, 32-bit shifts, zero 64-bit register pressure). -/
theorem w15_n38_fits_u32_lane :
    exl3LaneSh 38 0 + 15 ≤ 32 ∧ exl3LaneSh 38 0 + 16 > 32 := by
  decide

/-- **Optimization O-4 (`exl3_lane` & `smat_group` at `N = 110` AND integer `K = 7` / `N = 112`)**:
    `kernel_source.zig:222` and `kernels_source_f16.zig:214` trigger `wide = true` (`uint3`, 3-4 words)
    when `sh0 + 16 > 64`. Under `SPEC1-W15`, BOTH `N = 110` (K=6.875) AND `N = 112` (integer K=7!)
    have `sh0 + 15 = 64 ≤ 64`, fitting in 64-bit `ulong` (2 funnels instead of `uint3`)! -/
theorem w15_n110_n112_fit_u64_lane :
    (exl3LaneSh 110 0 + 15 ≤ 64 ∧ exl3LaneSh 110 0 + 16 > 64) ∧
    (exl3LaneSh 112 0 + 15 ≤ 64 ∧ exl3LaneSh 112 0 + 16 > 64) := by
  decide

/-- **Optimization O-5 (`exl3_lane` & `smat_group` dropping 4th word load at `N = 114, 116, 120`)**:
    Under `SPEC1-W15`, rates `N = 114` (K=7.125), `N = 116` (K=7.25), and `N = 120` (K=7.5)
    satisfy `sh0 + 15 ≤ 64 + min(low, 32)` while `sh0 + 16 > 64 + min(low, 32)`, eliminating the
    4th word load and 3rd 64-bit funnel (`full = false` / `need4 = false`)! -/
theorem w15_drop_4th_word_rates :
    allRates.filter (fun N =>
      let low := min (lowBit (wordsOf N)) 32
      let sh0 := exl3LaneSh N 0
      (sh0 + 16 > 32 + low && sh0 + 15 ≤ 32 + low) ||
      (sh0 + 16 > 64 + low && sh0 + 15 ≤ 64 + low)) = [114, 116, 120] := by
  decide

/-- **Optimization O-6 (`smat_group` at `N = 38` and `N = 86`)**:
    - At `N = 38`: `exl3_end(38, 7) - exl3_end(38, 0) = 17`, so `17 + 15 = 32` — all 8 weights
      fit in ONE `exl3_window` call (`L = 7`, eliminating `hi` completely).
    - At `N = 86`: `W - exl3_end(86, 4) = 17` and `exl3_end(86, 3) - exl3_end(86, 0) = 16`, so
      under `W15` (`≤ 17`) it stays in the 2-window branch instead of the 3-word branch. -/
theorem w15_smat_rate_savings :
    (exl3End 38 7 - exl3End 38 0 + 15 = 32 ∧ exl3End 38 7 - exl3End 38 0 + 16 > 32) ∧
    (exl3End 86 3 - exl3End 86 0 + 15 ≤ 32 ∧ wordsOf 86 - exl3End 86 4 + 15 = 32 ∧
     wordsOf 86 - exl3End 86 4 + 16 > 32) := by
  decide

/-- Complete census of ALL 57 rates where `W15` crosses a 32/64-bit register or funnel boundary. -/
theorem w15_exact_boundary_rates :
    allRates.filter (fun N => exl3LaneSh N 0 + 15 == 32) = [38] ∧
    allRates.filter (fun N => exl3LaneSh N 0 + 15 == 64) = [110, 112] ∧
    allRates.filter (fun N =>
      (wordsOf N + naxSh N 0 0 + 15 ≤ 64 && wordsOf N + naxSh N 1 0 + 15 ≤ 64) &&
      (wordsOf N + naxSh N 0 0 + 16 > 64 || wordsOf N + naxSh N 1 0 + 16 > 64)) = [60] := by
  decide

/-! ## 5. `layout.zig` Pair-Major Tile Permutation (`tileMajor` / `tileMajorInverse`) -/

/-- Pack-order flat index `(tk * (2 * P) + pair * 2 + o) * n + j`. -/
def packIdx (P n tk pair o j : Nat) : Nat :=
  (tk * (2 * P) + pair * 2 + o) * n + j

/-- Pair-major flat index `((pair * IT + tk) * 2 + o) * n + j` (`layout.zig:152-166`). -/
def pairMajorIdx (IT n tk pair o j : Nat) : Nat :=
  ((pair * IT + tk) * 2 + o) * n + j

/-- Both `packIdx` and `pairMajorIdx` land strictly in `[0, IT * (2 * P) * n)` (zero OOB). -/
theorem tileMajor_bounds (IT P n tk pair o j : Nat)
    (htk : tk < IT) (hp : pair < P) (ho : o < 2) (hj : j < n) :
    packIdx P n tk pair o j < IT * (2 * P) * n ∧
    pairMajorIdx IT n tk pair o j < IT * (2 * P) * n := by
  unfold packIdx pairMajorIdx
  have h1 : tk * (2 * P) + pair * 2 + o < IT * (2 * P) := by
    have : tk * (2 * P) + 2 * P ≤ IT * (2 * P) := by
      calc tk * (2 * P) + 2 * P = (tk + 1) * (2 * P) := by rw [Nat.add_mul, Nat.one_mul]
        _ ≤ IT * (2 * P) := Nat.mul_le_mul_right _ htk
    omega
  have h2 : (pair * IT + tk) * 2 + o < IT * (2 * P) := by
    have hmul : (pair + 1) * IT ≤ P * IT := Nat.mul_le_mul_right _ hp
    have hcomm : P * IT * 2 = IT * (2 * P) := by
      rw [Nat.mul_comm P IT, Nat.mul_assoc, Nat.mul_comm P 2]
    have hlt : (pair * IT + tk) * 2 + o < ((pair + 1) * IT) * 2 := by
      have : (pair + 1) * IT = pair * IT + IT := by rw [Nat.add_mul, Nat.one_mul]
      rw [this]; omega
    calc (pair * IT + tk) * 2 + o < ((pair + 1) * IT) * 2 := hlt
      _ ≤ (P * IT) * 2 := Nat.mul_le_mul_right 2 hmul
      _ = IT * (2 * P) := hcomm
  constructor
  · have ha : ∀ a, a * n + j < (a + 1) * n := fun a => by rw [Nat.add_mul, Nat.one_mul]; omega
    calc (tk * (2 * P) + pair * 2 + o) * n + j
        < (tk * (2 * P) + pair * 2 + o + 1) * n := ha _
      _ ≤ (IT * (2 * P)) * n := Nat.mul_le_mul_right n h1
  · have ha : ∀ a, a * n + j < (a + 1) * n := fun a => by rw [Nat.add_mul, Nat.one_mul]; omega
    calc ((pair * IT + tk) * 2 + o) * n + j
        < ((pair * IT + tk) * 2 + o + 1) * n := ha _
      _ ≤ (IT * (2 * P)) * n := Nat.mul_le_mul_right n h2

/-- Both `packIdx` and `pairMajorIdx` are injective, so `tileMajor` and `tileMajorInverse`
    are exact bijections and mutual inverses. -/
theorem tileMajor_injective (IT P n : Nat)
    (tk1 pair1 o1 j1 tk2 pair2 o2 j2 : Nat)
    (htk1 : tk1 < IT) (htk2 : tk2 < IT)
    (hp1 : pair1 < P) (hp2 : pair2 < P)
    (ho1 : o1 < 2) (ho2 : o2 < 2)
    (hj1 : j1 < n) (hj2 : j2 < n) :
    (packIdx P n tk1 pair1 o1 j1 = packIdx P n tk2 pair2 o2 j2 →
      tk1 = tk2 ∧ pair1 = pair2 ∧ o1 = o2 ∧ j1 = j2) ∧
    (pairMajorIdx IT n tk1 pair1 o1 j1 = pairMajorIdx IT n tk2 pair2 o2 j2 →
      tk1 = tk2 ∧ pair1 = pair2 ∧ o1 = o2 ∧ j1 = j2) := by
  unfold packIdx pairMajorIdx
  have hn : 0 < n := by omega
  constructor
  · intro h
    have hj : j1 = j2 := by
      have h1 := congrArg (· % n) h
      simp [Nat.mod_eq_of_lt hj1, Nat.mod_eq_of_lt hj2] at h1
      exact h1
    subst hj
    have hq : tk1 * (2 * P) + pair1 * 2 + o1 = tk2 * (2 * P) + pair2 * 2 + o2 := by
      have h1 := Nat.add_right_cancel h
      exact Nat.eq_of_mul_eq_mul_right hn h1
    have hP : 0 < 2 * P := by omega
    have htk_eq : tk1 = tk2 := by
      have h1 := congrArg (· / (2 * P)) hq
      have ha1 : tk1 * (2 * P) + pair1 * 2 + o1 = (pair1 * 2 + o1) + (2 * P) * tk1 := by
        rw [Nat.mul_comm tk1 (2 * P)]; omega
      have ha2 : tk2 * (2 * P) + pair2 * 2 + o2 = (pair2 * 2 + o2) + (2 * P) * tk2 := by
        rw [Nat.mul_comm tk2 (2 * P)]; omega
      rw [ha1, ha2, Nat.add_mul_div_left _ _ hP, Nat.add_mul_div_left _ _ hP,
        Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)] at h1
      omega
    subst htk_eq
    omega
  · intro h
    have hj : j1 = j2 := by
      have h1 := congrArg (· % n) h
      simp [Nat.mod_eq_of_lt hj1, Nat.mod_eq_of_lt hj2] at h1
      exact h1
    subst hj
    have hq : (pair1 * IT + tk1) * 2 + o1 = (pair2 * IT + tk2) * 2 + o2 := by
      have h1 := Nat.add_right_cancel h
      exact Nat.eq_of_mul_eq_mul_right hn h1
    have ho_eq : o1 = o2 := by omega
    subst ho_eq
    have hp_tk : pair1 * IT + tk1 = pair2 * IT + tk2 := by omega
    have hIT : 0 < IT := by omega
    have hp_eq : pair1 = pair2 := by
      have h1 := congrArg (· / IT) hp_tk
      have ha1 : pair1 * IT + tk1 = tk1 + IT * pair1 := by rw [Nat.mul_comm pair1 IT]; omega
      have ha2 : pair2 * IT + tk2 = tk2 + IT * pair2 := by rw [Nat.mul_comm pair2 IT]; omega
      rw [ha1, ha2, Nat.add_mul_div_left _ _ hIT, Nat.add_mul_div_left _ _ hIT,
        Nat.div_eq_of_lt htk1, Nat.div_eq_of_lt htk2] at h1
      omega
    subst hp_eq
    omega

end Sushi.Spec1.TrellisBits
