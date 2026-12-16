/-
  Spec1PullQuantile.lean
  Formal verification of SPEC1 Lever 2 1D Sorted Pull (`sg_pull_soa`) + 128-bin quantile LUT:
    - Monotonic equal-mass quantile partition `bin_off[0..128]` covering `[0, 32768)` (`w15`)
      and `[0, 65536)` (`w16`) with zero gaps, zero empty bins, zero OOB reads
    - Exact specification & dead-clamp proof for branchless `spec1_bin128`
    - Exact specification, monotonicity & zero-OOB proof for `buildPullTables` per-state LUT
      and SOA memory indexing `(start + i) * edges + e < 2^w`
    - Exact 1D distance lower bound outside `[s, s + M)` over ANY linearly ordered commutative ring
    - Exact global 1D nearest-codeword theorem, zero-extra-load Viterbi optimality certificate,
      and worst-case per-step Viterbi excess-error bound

  Source references (Sushi `origin/main` = 0ad4d62e0):
    - `src/encoder/spec1_kernel.zig:1305-1445` (`pullWindowM`, `buildPullTables`)
    - `src/encoder/spec1_kernel.zig:1456-1530` (`spec1_bin128`, `emitPullLutScan`)
    - `src/encoder/spec1_kernel.zig:1535-1876` (`pullWavaSource`, `pullScaleSource`)
-/

import Std

namespace BentoSpec1.PullQuantile

/-! ## 1. Abstract Linearly Ordered Commutative Ring (Instantiates to `ℝ`, `ℚ`, `ℤ`) -/

/-- Minimal linearly ordered commutative ring interface (zero axioms, instantiates to `ℤ`, `ℚ`, `ℝ`). -/
class OrdCommRing (R : Type) extends Add R, Sub R, Mul R, Neg R, Zero R, One R, LE R, LT R where
  decLe : DecidableRel (· ≤ · : R → R → Prop)
  decLt : DecidableRel (· < · : R → R → Prop)
  add_comm : ∀ a b : R, a + b = b + a
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  zero_add : ∀ a : R, 0 + a = a
  add_neg : ∀ a : R, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + (-b)
  mul_comm : ∀ a b : R, a * b = b * a
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a
  lt_iff_not_ge : ∀ a b : R, a < b ↔ ¬ (b ≤ a)
  add_le_add_left : ∀ {a b : R}, a ≤ b → ∀ c : R, c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b

instance instDecLe {R : Type} [OrdCommRing R] : DecidableRel (· ≤ · : R → R → Prop) :=
  OrdCommRing.decLe

instance instDecLt {R : Type} [OrdCommRing R] : DecidableRel (· < · : R → R → Prop) :=
  OrdCommRing.decLt

section OrdCommRingLemmas
variable {R : Type} [OrdCommRing R]

theorem add_zero_r (a : R) : a + 0 = a := by
  rw [OrdCommRing.add_comm, OrdCommRing.zero_add]

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  rw [OrdCommRing.add_comm a c, OrdCommRing.add_comm b c]
  exact OrdCommRing.add_le_add_left h c

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrdCommRing.le_trans (add_le_add_right h1 c) (OrdCommRing.add_le_add_left h2 b)

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b := by
  have hnot := (OrdCommRing.lt_iff_not_ge a b).mp h
  rcases OrdCommRing.le_total a b with hab | hba
  · exact hab
  · exact absurd hba hnot

theorem lt_of_le_of_lt {a b c : R} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rw [OrdCommRing.lt_iff_not_ge] at h2 ⊢
  intro hca
  exact h2 (OrdCommRing.le_trans hca h1)

theorem lt_of_lt_of_le {a b c : R} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rw [OrdCommRing.lt_iff_not_ge] at h1 ⊢
  intro hca
  exact h1 (OrdCommRing.le_trans h2 hca)

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : 0 ≤ b - a := by
  rw [OrdCommRing.sub_eq_add_neg]
  have h1 := add_le_add_right h (-a)
  rw [OrdCommRing.add_neg] at h1
  exact h1

theorem sub_le_sub_left {a b : R} (h : a ≤ b) (c : R) : c - b ≤ c - a := by
  have hba : 0 ≤ b - a := sub_nonneg_of_le h
  have h1 := OrdCommRing.add_le_add_left hba (c - b)
  rw [add_zero_r] at h1
  have hsimp : (c - b) + (b - a) = c - a := by
    rw [OrdCommRing.sub_eq_add_neg, OrdCommRing.sub_eq_add_neg, OrdCommRing.sub_eq_add_neg]
    rw [OrdCommRing.add_assoc, ← OrdCommRing.add_assoc (-b) b (-a)]
    rw [OrdCommRing.add_comm (-b) b, OrdCommRing.add_neg, OrdCommRing.zero_add]
  rw [hsimp] at h1
  exact h1

theorem sub_le_sub_right {a b : R} (h : a ≤ b) (c : R) : a - c ≤ b - c := by
  rw [OrdCommRing.sub_eq_add_neg, OrdCommRing.sub_eq_add_neg]
  exact add_le_add_right h (-c)

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [OrdCommRing.mul_comm, OrdCommRing.left_distrib, OrdCommRing.mul_comm c a, OrdCommRing.mul_comm c b]

theorem mul_zero_r (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 := by
    rw [← OrdCommRing.left_distrib, OrdCommRing.zero_add]
  have h1 := congrArg (fun x => x + -(a * 0)) h
  rw [OrdCommRing.add_assoc, OrdCommRing.add_neg, add_zero_r] at h1
  exact h1

theorem mul_neg_r (a b : R) : a * (-b) = -(a * b) := by
  have h : a * b + a * (-b) = 0 := by
    rw [← OrdCommRing.left_distrib, OrdCommRing.add_neg, mul_zero_r]
  have h1 := congrArg (fun x => -(a * b) + x) h
  rw [← OrdCommRing.add_assoc, OrdCommRing.add_comm (-(a * b)) (a * b),
      OrdCommRing.add_neg, OrdCommRing.zero_add, add_zero_r] at h1
  exact h1

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [mul_neg_r, OrdCommRing.mul_comm (-a) b, mul_neg_r, OrdCommRing.mul_comm b a]
  have h : -(a * b) + -(-(a * b)) = 0 := OrdCommRing.add_neg _
  have h2 : a * b + -(a * b) = 0 := OrdCommRing.add_neg _
  have h3 := congrArg (fun x => a * b + x) h
  rw [← OrdCommRing.add_assoc, h2, OrdCommRing.zero_add, add_zero_r] at h3
  exact h3

theorem neg_sub (a b : R) : -(a - b) = b - a := by
  have h : (a - b) + (b - a) = 0 := by
    rw [OrdCommRing.sub_eq_add_neg, OrdCommRing.sub_eq_add_neg]
    rw [OrdCommRing.add_assoc, ← OrdCommRing.add_assoc (-b) b (-a)]
    rw [OrdCommRing.add_comm (-b) b, OrdCommRing.add_neg, OrdCommRing.zero_add, OrdCommRing.add_neg]
  have h1 := congrArg (fun x => -(a - b) + x) h
  rw [← OrdCommRing.add_assoc, OrdCommRing.add_comm (-(a - b)) (a - b),
      OrdCommRing.add_neg, OrdCommRing.zero_add, add_zero_r] at h1
  exact h1.symm

def sq (x : R) : R := x * x

theorem sq_neg (x : R) : sq (-x) = sq x := neg_mul_neg x x

theorem sq_sub_comm (a b : R) : sq (a - b) = sq (b - a) := by
  rw [← neg_sub a b, sq_neg]

/-- Monotonicity of squaring on non-negative elements: `0 ≤ a ≤ b → a² ≤ b²`. -/
theorem sq_le_sq_of_nonneg {a b : R} (ha : 0 ≤ a) (hab : a ≤ b) : sq a ≤ sq b := by
  have hb : 0 ≤ b := OrdCommRing.le_trans ha hab
  have hba : 0 ≤ b - a := sub_nonneg_of_le hab
  have hab_nonneg : 0 ≤ a + b := by
    have := add_le_add ha hb
    rw [OrdCommRing.zero_add] at this
    exact this
  have hprod : 0 ≤ (b - a) * (a + b) := OrdCommRing.mul_nonneg hba hab_nonneg
  have hexpand : (b - a) * (a + b) = sq b - sq a := by
    unfold sq
    rw [OrdCommRing.sub_eq_add_neg, right_distrib, OrdCommRing.left_distrib, OrdCommRing.left_distrib]
    rw [OrdCommRing.mul_comm (-a) a, mul_neg_r, OrdCommRing.mul_comm (-a) b, mul_neg_r]
    rw [OrdCommRing.mul_comm b a]
    -- (a*b + b*b) + (-(a*a) + -(b*a)) = b*b - a*a
    rw [OrdCommRing.sub_eq_add_neg]
    have hcomm : (a * b + b * b) + (-(a * a) + -(a * b)) = b * b + -(a * a) := by
      rw [OrdCommRing.add_comm (a * b) (b * b)]
      rw [OrdCommRing.add_assoc (b * b) (a * b)]
      rw [OrdCommRing.add_comm (-(a * a)) (-(a * b))]
      rw [← OrdCommRing.add_assoc (a * b) (-(a * b)) (-(a * a))]
      rw [OrdCommRing.add_neg, OrdCommRing.zero_add]
    exact hcomm
  rw [hexpand] at hprod
  have h1 := add_le_add_right hprod (sq a)
  rw [OrdCommRing.zero_add, OrdCommRing.sub_eq_add_neg, OrdCommRing.add_assoc,
      OrdCommRing.add_comm (-(sq a)) (sq a), OrdCommRing.add_neg, add_zero_r] at h1
  exact h1

theorem sq_nonneg (x : R) : 0 ≤ sq x := by
  rcases OrdCommRing.le_total 0 x with h | h
  · exact OrdCommRing.mul_nonneg h h
  · have hneg : 0 ≤ -x := by
      have := sub_nonneg_of_le h
      rw [OrdCommRing.sub_eq_add_neg, OrdCommRing.zero_add] at this
      exact this
    rw [← sq_neg]
    exact OrdCommRing.mul_nonneg hneg hneg

end OrdCommRingLemmas

/-- Concrete instance for `Int` (verifies `OrdCommRing` is satisfiable with zero axioms). -/
instance : OrdCommRing Int where
  decLe := inferInstance
  decLt := inferInstance
  add_comm := Int.add_comm
  add_assoc := Int.add_assoc
  zero_add := Int.zero_add
  add_neg := Int.add_right_neg
  sub_eq_add_neg := fun _ _ => Int.sub_eq_add_neg
  mul_comm := Int.mul_comm
  mul_assoc := Int.mul_assoc
  left_distrib := Int.mul_add
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_total := Int.le_total
  lt_iff_not_ge := fun a b => by omega
  add_le_add_left := fun h c => by omega
  mul_nonneg := Int.mul_nonneg

/-! ## 2. 128-Bin Equal-Mass Quantile Partition `bin_off[0..128]` (`w15` & `w16`) -/

def pullNumBins : Nat := 128

/-- Quantile partition offsets `bin_off[0..128]` for a `2^w`-entry sorted codebook (`w ≥ 7`). -/
def binOff (w b : Nat) : Nat := (b * 2 ^ w) / pullNumBins

/-- Exact bucket structure for `w ≥ 7` (in particular `w = 15`, `2^15 = 32768`, bucket width `256`,
    and `w = 16`, `2^16 = 65536`, bucket width `512`):
    - `binOff w 0 = 0` and `binOff w 128 = 2^w`,
    - Uniform width `binOff w (b + 1) - binOff w b = 2^(w - 7) > 0` (ZERO empty buckets!),
    - Strictly monotonic: `b1 < b2 → binOff w b1 < binOff w b2`,
    - Exact covering of `[0, 2^w)`: every `idx < 2^w` lies in `[binOff w b, binOff w (b + 1))`
      for the unique bin `b = idx / 2^(w - 7) < 128`! -/
theorem binOff_eq_mul {w : Nat} (hw : 7 ≤ w) (b : Nat) :
    binOff w b = b * 2 ^ (w - 7) := by
  unfold binOff pullNumBins
  have hpow : 2 ^ w = 2 ^ (w - 7) * 128 := by
    have h7 : 128 = 2 ^ 7 := by decide
    rw [h7, ← Nat.pow_add, Nat.sub_add_cancel hw]
  rw [hpow, ← Nat.mul_assoc, Nat.mul_div_cancel _ (by omega)]

theorem binOff_partition_exact {w : Nat} (hw : 7 ≤ w) :
    binOff w 0 = 0 ∧
    binOff w 128 = 2 ^ w ∧
    (∀ b, binOff w (b + 1) = binOff w b + 2 ^ (w - 7)) ∧
    (∀ b, binOff w b < binOff w (b + 1)) ∧
    (∀ idx, idx < 2 ^ w →
      let b := idx / 2 ^ (w - 7)
      b < 128 ∧ binOff w b ≤ idx ∧ idx < binOff w (b + 1)) := by
  have hpos : 0 < 2 ^ (w - 7) := Nat.two_pow_pos _
  have h128 : 128 * 2 ^ (w - 7) = 2 ^ w := by
    have h7 : 128 = 2 ^ 7 := by decide
    rw [h7, ← Nat.pow_add, Nat.add_sub_of_le hw]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [binOff_eq_mul hw]
  · rw [binOff_eq_mul hw, h128]
  · intro b
    rw [binOff_eq_mul hw, binOff_eq_mul hw, Nat.succ_mul]
  · intro b
    rw [binOff_eq_mul hw, binOff_eq_mul hw, Nat.succ_mul]
    omega
  · intro idx hidx
    dsimp only
    rw [binOff_eq_mul hw, binOff_eq_mul hw]
    refine ⟨?_, ?_, ?_⟩
    · rw [Nat.div_lt_iff_lt_mul hpos, h128]
      exact hidx
    · exact Nat.div_mul_le_self idx (2 ^ (w - 7))
    · have hdiv := Nat.div_add_mod idx (2 ^ (w - 7))
      have hmod := Nat.mod_lt idx hpos
      rw [Nat.mul_comm] at hdiv
      rw [Nat.succ_mul]
      omega

/-- Exact `SPEC1-W15` (`32768`) and `SPEC1-W16` (`65536`) quantile bucket constants. -/
theorem binOff_w15_w16_concrete :
    binOff 15 0 = 0 ∧ binOff 15 128 = 32768 ∧
    (∀ b < 128, binOff 15 (b + 1) - binOff 15 b = 256) ∧
    binOff 16 0 = 0 ∧ binOff 16 128 = 65536 ∧
    (∀ b < 128, binOff 16 (b + 1) - binOff 16 b = 512) := by
  refine ⟨by decide, by decide, ?_, by decide, by decide, ?_⟩
  · intro b _
    rw [binOff_eq_mul (by omega), binOff_eq_mul (by omega), Nat.succ_mul]
    omega
  · intro b _
    rw [binOff_eq_mul (by omega), binOff_eq_mul (by omega), Nat.succ_mul]
    omega

/-! ## 3. Exact Verification of Branchless `spec1_bin128` (`spec1_kernel.zig:1456-1470`) -/

/-- Generic power-of-2 branchless lower-bound search matching BOTH `spec1_bin128` (`d = 7`, `N = 128`)
    and `buildPullTables` (`d = kn ∈ {5, 6, 7, 8}`, `N = 2^kn`):
    Starting from `lo = 0` and `step = 2^(d-1), 2^(d-2), ..., 1`, tests `arr[lo + step - 1] < t`
    and if true advances `lo := lo + step`. -/
def bsearchStep {R : Type} [OrdCommRing R] {N : Nat} (arr : Fin N → R) (t : R) :
    (d : Nat) → (lo : Nat) → lo + 2 ^ d ≤ N → Nat
  | 0, lo, _ => lo
  | d + 1, lo, hbound =>
      let half := 2 ^ d
      have hprobe : lo + half - 1 < N := by
        have hpos : 0 < 2 ^ d := Nat.two_pow_pos d
        have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
        omega
      let lo' := if arr ⟨lo + half - 1, hprobe⟩ < t then lo + half else lo
      have hbound' : lo' + 2 ^ d ≤ N := by
        have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
        dsimp only [lo']
        split <;> omega
      bsearchStep arr t d lo' hbound'

/-- Exact invariant of `bsearchStep` on a monotonically non-decreasing array `arr`:
    1. Output `res` lies in `[lo, lo + 2^d - 1]` (NEVER reaches `lo + 2^d` — so for `N = 128`,
       `res ≤ 127` ALWAYS, proving `min(b, 127u)` at `spec1_kernel.zig:1466` is dead code!).
    2. Every index `< res` satisfies `arr[i] < t` (assuming prefix `[0, lo)` already did).
    3. If `res < lo + 2^d - 1`, then `t ≤ arr[res]`.
    4. Every probe `lo + half - 1` is strictly `< lo + 2^d - 1 < N`, so the last element
       `arr[N - 1]` (e.g. `q_bounds[127] = +inf`) is NEVER even read! -/
theorem bsearchStep_spec {R : Type} [OrdCommRing R] {N : Nat} (arr : Fin N → R) (t : R)
    (hmono : ∀ i j : Fin N, i.val ≤ j.val → arr i ≤ arr j) :
    ∀ (d lo : Nat) (hbound : lo + 2 ^ d ≤ N),
      (∀ i : Fin N, i.val < lo → arr i < t) →
      let res := bsearchStep arr t d lo hbound
      lo ≤ res ∧
      res < lo + 2 ^ d ∧
      (∀ i : Fin N, i.val < res → arr i < t) ∧
      (∀ hlt : res < lo + 2 ^ d - 1, t ≤ arr ⟨res, by omega⟩) := by
  intro d
  induction d with
  | zero =>
    intro lo hbound hpre
    dsimp only [bsearchStep]
    refine ⟨Nat.le_refl lo, by omega, hpre, ?_⟩
    intro hlt
    omega
  | succ d ih =>
    intro lo hbound hpre
    have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
    have hpos : 0 < 2 ^ d := Nat.two_pow_pos d
    have hprobe : lo + 2 ^ d - 1 < N := by omega
    dsimp only [bsearchStep]
    by_cases hcmp : arr ⟨lo + 2 ^ d - 1, hprobe⟩ < t
    · simp only [hcmp, ↓reduceIte]
      have hpre' : ∀ i : Fin N, i.val < lo + 2 ^ d → arr i < t := by
        intro i hi
        have hle : i.val ≤ lo + 2 ^ d - 1 := by omega
        exact lt_of_le_of_lt (hmono i ⟨lo + 2 ^ d - 1, hprobe⟩ hle) hcmp
      have hih := ih (lo + 2 ^ d) (by omega) hpre'
      rcases hih with ⟨hlo', hhi', hall', hge'⟩
      refine ⟨by omega, by omega, hall', ?_⟩
      intro hlt
      exact hge' (by omega)
    · simp only [hcmp, ↓reduceIte]
      have ht_le : t ≤ arr ⟨lo + 2 ^ d - 1, hprobe⟩ :=
        Decidable.byContradiction fun hnt => hcmp ((OrdCommRing.lt_iff_not_ge _ _).mpr hnt)
      have hih := ih lo (by omega) hpre
      rcases hih with ⟨hlo', hhi', hall', hge'⟩
      refine ⟨hlo', by omega, hall', ?_⟩
      intro hlt
      by_cases hlast : bsearchStep arr t d lo (by omega) < lo + 2 ^ d - 1
      · exact hge' hlast
      · have heq : bsearchStep arr t d lo (by omega) = lo + 2 ^ d - 1 := by omega
        have hfin : (⟨bsearchStep arr t d lo (by omega), by omega⟩ : Fin N) =
                    ⟨lo + 2 ^ d - 1, hprobe⟩ := Fin.ext heq
        rw [hfin]
        exact ht_le

/-- Exact model of `spec1_bin128(t, q_bounds)` (`src/encoder/spec1_kernel.zig:1456-1470`)
    WITHOUT the redundant `min(b, 127u)` clamp. Every probe index is statically proved `< 127`! -/
def spec1Bin128Raw {R : Type} [OrdCommRing R] (q_bounds : Fin 128 → R) (t : R) : Nat :=
  let b0 := 0
  let b1 := if q_bounds ⟨b0 + 63, by omega⟩ < t then b0 + 64 else b0
  have hb1 : b1 ≤ 64 := by dsimp [b1, b0]; split <;> omega
  let b2 := if q_bounds ⟨b1 + 31, by omega⟩ < t then b1 + 32 else b1
  have hb2 : b2 ≤ 96 := by dsimp [b2]; split <;> omega
  let b3 := if q_bounds ⟨b2 + 15, by omega⟩ < t then b2 + 16 else b2
  have hb3 : b3 ≤ 112 := by dsimp [b3]; split <;> omega
  let b4 := if q_bounds ⟨b3 + 7,  by omega⟩ < t then b3 + 8  else b3
  have hb4 : b4 ≤ 120 := by dsimp [b4]; split <;> omega
  let b5 := if q_bounds ⟨b4 + 3,  by omega⟩ < t then b4 + 4  else b4
  have hb5 : b5 ≤ 124 := by dsimp [b5]; split <;> omega
  let b6 := if q_bounds ⟨b5 + 1,  by omega⟩ < t then b5 + 2  else b5
  have hb6 : b6 ≤ 126 := by dsimp [b6]; split <;> omega
  if q_bounds ⟨b6, by omega⟩ < t then b6 + 1 else b6

/-- `spec1Bin128Raw` is definitionally identical to `bsearchStep q_bounds t 7 0 (by decide)`. -/
theorem spec1Bin128Raw_eq_bsearchStep {R : Type} [OrdCommRing R] (q_bounds : Fin 128 → R) (t : R) :
    spec1Bin128Raw q_bounds t = bsearchStep q_bounds t 7 0 (by decide) := by
  rfl

/-- **Exact Specification of `spec1_bin128`:**
    For ANY non-decreasing `q_bounds : Fin 128 → R` and target `t : R`:
    1. `b ≤ 127` ALWAYS (`min(b, 127u)` at `spec1_kernel.zig:1466` is provably dead code!).
    2. `∀ i < b, q_bounds[i] < t`.
    3. If `b < 127`, then `t ≤ q_bounds[b]`.
    4. Consequently, for interior bins `1 ≤ b ≤ 126`, `q_bounds[b - 1] < t ≤ q_bounds[b]`. -/
theorem spec1Bin128_exact {R : Type} [OrdCommRing R] (q_bounds : Fin 128 → R) (t : R)
    (hmono : ∀ i j : Fin 128, i.val ≤ j.val → q_bounds i ≤ q_bounds j) :
    let b := spec1Bin128Raw q_bounds t
    b ≤ 127 ∧
    (∀ i : Fin 128, i.val < b → q_bounds i < t) ∧
    (∀ hlt : b < 127, t ≤ q_bounds ⟨b, by omega⟩) := by
  have h := bsearchStep_spec q_bounds t hmono 7 0 (by decide) (fun i hi => by omega)
  rcases h with ⟨_, hlt128, hall, hge⟩
  dsimp only
  refine ⟨by rw [spec1Bin128Raw_eq_bsearchStep]; omega,
          by intro i hi; rw [spec1Bin128Raw_eq_bsearchStep] at hi; exact hall i hi,
          ?_⟩
  intro hlt
  have hlt' : bsearchStep q_bounds t 7 0 (by decide) < 0 + 2 ^ 7 - 1 := by
    rw [← spec1Bin128Raw_eq_bsearchStep]; omega
  have hfin : (⟨spec1Bin128Raw q_bounds t, by omega⟩ : Fin 128) =
              ⟨bsearchStep q_bounds t 7 0 (by decide), by omega⟩ :=
    Fin.ext (spec1Bin128Raw_eq_bsearchStep q_bounds t)
  rw [hfin]
  exact hge hlt'

/-- Monotonicity of `bsearchStep` in the target value `t`: `t1 ≤ t2 → lo(t1) ≤ lo(t2)`. -/
theorem bsearchStep_mono_target {R : Type} [OrdCommRing R] {N : Nat} (arr : Fin N → R)
    (hmono : ∀ i j : Fin N, i.val ≤ j.val → arr i ≤ arr j)
    {t1 t2 : R} (ht : t1 ≤ t2) (d : Nat) (hbound : 0 + 2 ^ d ≤ N) :
    bsearchStep arr t1 d 0 hbound ≤ bsearchStep arr t2 d 0 hbound := by
  have h1 := bsearchStep_spec arr t1 hmono d 0 hbound (fun _ h => by omega)
  have h2 := bsearchStep_spec arr t2 hmono d 0 hbound (fun _ h => by omega)
  rcases h1 with ⟨_, h1lt, h1all, _⟩
  rcases h2 with ⟨_, h2lt, _, h2ge⟩
  exact Decidable.byContradiction fun hnot => by
    have hgt : bsearchStep arr t2 d 0 hbound < bsearchStep arr t1 d 0 hbound := Nat.lt_of_not_le hnot
    have hlt2 : bsearchStep arr t2 d 0 hbound < 0 + 2 ^ d - 1 := by omega
    have hle_t2 : t2 ≤ arr ⟨bsearchStep arr t2 d 0 hbound, by omega⟩ := h2ge hlt2
    have hlt_t1 : arr ⟨bsearchStep arr t2 d 0 hbound, by omega⟩ < t1 :=
      h1all ⟨bsearchStep arr t2 d 0 hbound, by omega⟩ hgt
    have hcontra : t2 < t1 := lt_of_le_of_lt hle_t2 hlt_t1
    exact (OrdCommRing.lt_iff_not_ge t2 t1).mp hcontra ht

/-! ## 4. `buildPullTables` LUT Bounds, Monotonicity, Zero-OOB & TG SRAM Bounds -/

/-- Exact `spec1_kernel.pullWindowM` (`src/encoder/spec1_kernel.zig:1345-1349`). -/
def pullWindowM (kn : Nat) : Nat :=
  if kn ≥ 8 then 24 else if kn = 7 then 12 else 8

/-- Exact window start computed in `buildPullTables` (`src/encoder/spec1_kernel.zig:1433`). -/
def pullWindowStart (kn lo : Nat) : Nat :=
  let kk := 2 ^ kn
  let m := pullWindowM kn
  let half_m := m / 2
  let max_start := kk - m
  min (lo - half_m) max_start

/-- For all Lever 2 rates `kn ∈ {5, 6, 7, 8}` (`kk ∈ {32, 64, 128, 256}`):
    `8 ≤ pullWindowM kn ≤ 2^kn`, so every window is NON-EMPTY and fits inside `[0, 2^kn)`. -/
theorem pullWindowM_bounds {kn : Nat} (hlo : 5 ≤ kn) (hhi : kn ≤ 8) :
    8 ≤ pullWindowM kn ∧ pullWindowM kn ≤ 2 ^ kn ∧ pullWindowM kn % 2 = 0 := by
  have hcases : kn = 5 ∨ kn = 6 ∨ kn = 7 ∨ kn = 8 := by omega
  rcases hcases with rfl | rfl | rfl | rfl <;> decide

/-- `pullWindowStart` is monotonic in `lo` and ALWAYS satisfies `start ≤ kk - M`
    (proving `min(uint(bstarts[e]), max_start)` at `spec1_kernel.zig:1496` is redundant!). -/
theorem pullWindowStart_mono_and_bounded (kn : Nat) {lo1 lo2 : Nat} (hlo : lo1 ≤ lo2) :
    pullWindowStart kn lo1 ≤ pullWindowStart kn lo2 ∧
    pullWindowStart kn lo1 ≤ 2 ^ kn - pullWindowM kn := by
  unfold pullWindowStart
  dsimp only
  constructor
  · omega
  · exact Nat.min_le_right _ _

/-- **Zero-OOB SOA Read & Non-Empty Window Theorem (`spec1_kernel.zig:1496-1507`):**
    For any window width `w ∈ {15, 16}`, `kn ∈ {5, 6, 7, 8}`, any bin `b < 128`, any state
    `e < 2^(w - kn)`, and any in-window offset `i < pullWindowM kn`:
    1. `start + i < 2^kn` (window never exceeds sorted edge array).
    2. `(start + i) * edges + e < 2^w` (SOA load `tab[(start + i) * edges + e]` is strictly in
       `[0, 32768)` for `w15` and `[0, 65536)` for `w16` — ZERO OOB reads!).
    3. `b * edges + e < 128 * edges` (`bin_starts` lookup is strictly in-bounds!). -/
theorem pull_soa_zero_oob {w kn lo e i b : Nat}
    (hlo : 5 ≤ kn) (hhi : kn ≤ 8) (hknw : kn ≤ w)
    (he : e < 2 ^ (w - kn)) (hi : i < pullWindowM kn) (hb : b < 128) :
    let edges := 2 ^ (w - kn)
    let start := pullWindowStart kn lo
    start + i < 2 ^ kn ∧
    (start + i) * edges + e < 2 ^ w ∧
    b * edges + e < 128 * edges := by
  have hm := (pullWindowM_bounds hlo hhi).2.1
  have hst : pullWindowStart kn lo ≤ 2 ^ kn - pullWindowM kn :=
    (pullWindowStart_mono_and_bounded kn (Nat.le_refl lo)).2
  dsimp only
  have h1 : pullWindowStart kn lo + i < 2 ^ kn := by omega
  have hpow : 2 ^ kn * 2 ^ (w - kn) = 2 ^ w := by
    rw [← Nat.pow_add, Nat.add_sub_of_le hknw]
  refine ⟨h1, ?_, ?_⟩
  · calc (pullWindowStart kn lo + i) * 2 ^ (w - kn) + e
        < (pullWindowStart kn lo + i) * 2 ^ (w - kn) + 2 ^ (w - kn) := Nat.add_lt_add_left he _
      _ = (pullWindowStart kn lo + i + 1) * 2 ^ (w - kn) := by rw [Nat.succ_mul]
      _ ≤ 2 ^ kn * 2 ^ (w - kn) := Nat.mul_le_mul_right _ h1
      _ = 2 ^ w := hpow
  · calc b * 2 ^ (w - kn) + e
        < b * 2 ^ (w - kn) + 2 ^ (w - kn) := Nat.add_lt_add_left he _
      _ = (b + 1) * 2 ^ (w - kn) := by rw [Nat.succ_mul]
      _ ≤ 128 * 2 ^ (w - kn) := Nat.mul_le_mul_right _ hb

/-- **Exact SOA Bijection Theorem:** `(r, e) ↦ r * 2^(w - kn) + e` is a bijection from
    `Fin (2^kn) × Fin (2^(w - kn))` onto `Fin (2^w)` (every one of the `32768` / `65536`
    codewords appears in exactly one `(r, e)` slot). -/
theorem pull_soa_bijection {w kn : Nat} (hkn : kn ≤ w) :
    (∀ (r : Fin (2 ^ kn)) (e : Fin (2 ^ (w - kn))),
      r.val * 2 ^ (w - kn) + e.val < 2 ^ w) ∧
    (∀ (r1 r2 : Fin (2 ^ kn)) (e1 e2 : Fin (2 ^ (w - kn))),
      r1.val * 2 ^ (w - kn) + e1.val = r2.val * 2 ^ (w - kn) + e2.val →
      r1 = r2 ∧ e1 = e2) ∧
    (∀ idx : Fin (2 ^ w),
      ∃ (r : Fin (2 ^ kn)) (e : Fin (2 ^ (w - kn))),
        r.val * 2 ^ (w - kn) + e.val = idx.val) := by
  have hpos : 0 < 2 ^ (w - kn) := Nat.two_pow_pos _
  have hpow : 2 ^ kn * 2 ^ (w - kn) = 2 ^ w := by
    rw [← Nat.pow_add, Nat.add_sub_of_le hkn]
  refine ⟨?_, ?_, ?_⟩
  · intro r e
    calc r.val * 2 ^ (w - kn) + e.val
        < r.val * 2 ^ (w - kn) + 2 ^ (w - kn) := Nat.add_lt_add_left e.isLt _
      _ = (r.val + 1) * 2 ^ (w - kn) := by rw [Nat.succ_mul]
      _ ≤ 2 ^ kn * 2 ^ (w - kn) := Nat.mul_le_mul_right _ r.isLt
      _ = 2 ^ w := hpow
  · intro r1 r2 e1 e2 heq
    have hd : (r1.val * 2 ^ (w - kn) + e1.val) / 2 ^ (w - kn) =
              (r2.val * 2 ^ (w - kn) + e2.val) / 2 ^ (w - kn) := congrArg (· / 2 ^ (w - kn)) heq
    have hm : (r1.val * 2 ^ (w - kn) + e1.val) % 2 ^ (w - kn) =
              (r2.val * 2 ^ (w - kn) + e2.val) % 2 ^ (w - kn) := congrArg (· % 2 ^ (w - kn)) heq
    rw [Nat.mul_comm r1.val, Nat.mul_comm r2.val,
        Nat.mul_add_div hpos, Nat.mul_add_div hpos,
        Nat.div_eq_of_lt e1.isLt, Nat.div_eq_of_lt e2.isLt, Nat.add_zero, Nat.add_zero] at hd
    rw [Nat.mul_comm r1.val, Nat.mul_comm r2.val,
        Nat.mul_add_mod, Nat.mul_add_mod,
        Nat.mod_eq_of_lt e1.isLt, Nat.mod_eq_of_lt e2.isLt] at hm
    exact ⟨Fin.ext hd, Fin.ext hm⟩
  · intro idx
    refine ⟨⟨idx.val / 2 ^ (w - kn), ?_⟩, ⟨idx.val % 2 ^ (w - kn), Nat.mod_lt _ hpos⟩, ?_⟩
    · rw [Nat.div_lt_iff_lt_mul hpos, hpow]
      exact idx.isLt
    · have h := Nat.div_add_mod idx.val (2 ^ (w - kn))
      rw [Nat.mul_comm] at h
      exact h

/-- TG SRAM safety for ALL `pullEligible` configurations (`w ∈ {15, 16}`, `k_min ∈ {5, 6, 7, 8}`):
    `2 * max(sm, 512) * 2 ≤ 32768` bytes (with `4` bytes headroom for `sh_meta[1]`). -/
theorem pull_tg_sram_fits :
    ∀ w ∈ [15, 16], ∀ k_min ∈ [5, 6, 7, 8],
      let sm := 2 ^ (w - k_min)
      let cstride := max sm 512
      2 * cstride * 2 + 4 ≤ 32768 := by
  decide

/-! ## 5. Exact 1D Distance Lower Bounds Outside `[s, s + M)` & Global Optimality Certificates -/

section DistanceBounds
variable {R : Type} [OrdCommRing R]

/-- **Left-Tail 1D Distance Lower Bound:**
    If `w : Fin kk → R` is sorted non-decreasing, `r < s`, and `w[s - 1] ≤ t`, then
    `(w[s - 1] - t)² ≤ (w[r] - t)²`. -/
theorem dist_sq_lower_bound_left {kk : Nat} (w : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t : R) {s : Nat} (hs : 0 < s) (hskk : s ≤ kk)
    {r : Fin kk} (hr : r.val < s)
    (ht : w ⟨s - 1, by omega⟩ ≤ t) :
    sq (w ⟨s - 1, by omega⟩ - t) ≤ sq (w r - t) := by
  rw [sq_sub_comm (w ⟨s - 1, by omega⟩) t, sq_sub_comm (w r) t]
  have hwle : w r ≤ w ⟨s - 1, by omega⟩ := hsorted r ⟨s - 1, by omega⟩ (show r.val ≤ s - 1 by omega)
  have h0 : 0 ≤ t - w ⟨s - 1, by omega⟩ := sub_nonneg_of_le ht
  have hle : t - w ⟨s - 1, by omega⟩ ≤ t - w r := sub_le_sub_left hwle t
  exact sq_le_sq_of_nonneg h0 hle

/-- **Left-Boundary (In-Window Endpoint) Lower Bound:**
    Using `w[s]` (already loaded at `i = 0` in `emitPullLutScan`!):
    if `r < s` and `w[s] ≤ t`, then `(w[s] - t)² ≤ (w[r] - t)²`. -/
theorem dist_sq_lower_bound_left_endpoint {kk : Nat} (w : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t : R) {s : Nat} (hskk : s < kk)
    {r : Fin kk} (hr : r.val < s)
    (ht : w ⟨s, hskk⟩ ≤ t) :
    sq (w ⟨s, hskk⟩ - t) ≤ sq (w r - t) := by
  rw [sq_sub_comm (w ⟨s, hskk⟩) t, sq_sub_comm (w r) t]
  have hwle : w r ≤ w ⟨s, hskk⟩ := hsorted r ⟨s, hskk⟩ (show r.val ≤ s by omega)
  have h0 : 0 ≤ t - w ⟨s, hskk⟩ := sub_nonneg_of_le ht
  have hle : t - w ⟨s, hskk⟩ ≤ t - w r := sub_le_sub_left hwle t
  exact sq_le_sq_of_nonneg h0 hle

/-- **Right-Tail 1D Distance Lower Bound:**
    If `w : Fin kk → R` is sorted non-decreasing, `s + M ≤ r`, and `t ≤ w[s + M]`, then
    `(w[s + M] - t)² ≤ (w[r] - t)²`. -/
theorem dist_sq_lower_bound_right {kk : Nat} (w : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t : R) {s M : Nat} (hhi : s + M < kk)
    {r : Fin kk} (hr : s + M ≤ r.val)
    (ht : t ≤ w ⟨s + M, hhi⟩) :
    sq (w ⟨s + M, hhi⟩ - t) ≤ sq (w r - t) := by
  have hwle : w ⟨s + M, hhi⟩ ≤ w r := hsorted ⟨s + M, hhi⟩ r hr
  have h0 : 0 ≤ w ⟨s + M, hhi⟩ - t := sub_nonneg_of_le ht
  have hle : w ⟨s + M, hhi⟩ - t ≤ w r - t := sub_le_sub_right hwle t
  exact sq_le_sq_of_nonneg h0 hle

/-- **Right-Boundary (In-Window Endpoint) Lower Bound:**
    Using `w[s + M - 1]` (already loaded at `i = M - 1` in `emitPullLutScan`!):
    if `s + M ≤ r` and `t ≤ w[s + M - 1]`, then `(w[s + M - 1] - t)² ≤ (w[r] - t)²`. -/
theorem dist_sq_lower_bound_right_endpoint {kk : Nat} (w : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t : R) {s M : Nat} (hM : 0 < M) (hhi : s + M ≤ kk)
    {r : Fin kk} (hr : s + M ≤ r.val)
    (ht : t ≤ w ⟨s + M - 1, by omega⟩) :
    sq (w ⟨s + M - 1, by omega⟩ - t) ≤ sq (w r - t) := by
  have hwle : w ⟨s + M - 1, by omega⟩ ≤ w r := hsorted ⟨s + M - 1, by omega⟩ r (show s + M - 1 ≤ r.val by omega)
  have h0 : 0 ≤ w ⟨s + M - 1, by omega⟩ - t := sub_nonneg_of_le ht
  have hle : w ⟨s + M - 1, by omega⟩ - t ≤ w r - t := sub_le_sub_right hwle t
  exact sq_le_sq_of_nonneg h0 hle

/-- **Exact Global 1D Nearest-Codeword Containment Theorem:**
    Let `[s, s + M)` be a non-empty window (`M ≥ 1`, `s + M ≤ kk`) in sorted `w : Fin kk → R`.
    Whenever the window brackets `t` (clamped at array boundaries):
      `(s = 0 ∨ w[s] ≤ t)` AND `(s + M = kk ∨ t ≤ w[s + M - 1])`,
    for EVERY codeword `r : Fin kk` outside or inside the window, there is an in-window codeword
    `r' ∈ [s, s + M)` with `(w[r'] - t)² ≤ (w[r] - t)²`.
    Hence the pruned window `[s, s + M)` **ALWAYS contains the exact global 1D nearest codeword**! -/
theorem window_contains_global_1d_nearest {kk : Nat} (w : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t : R) {s M : Nat} (hM : 0 < M) (hhi : s + M ≤ kk)
    (hleft : s = 0 ∨ w ⟨s, by omega⟩ ≤ t)
    (hright : s + M = kk ∨ t ≤ w ⟨s + M - 1, by omega⟩) :
    ∀ r : Fin kk, ∃ r' : Fin kk,
      s ≤ r'.val ∧ r'.val < s + M ∧ sq (w r' - t) ≤ sq (w r - t) := by
  intro r
  by_cases hlt : r.val < s
  · rcases hleft with hs0 | hle
    · omega
    · refine ⟨⟨s, by omega⟩, Nat.le_refl s, show s < s + M by omega, ?_⟩
      exact dist_sq_lower_bound_left_endpoint w hsorted t (by omega) hlt hle
  · by_cases hge : s + M ≤ r.val
    · rcases hright with htop | hle
      · omega
      · refine ⟨⟨s + M - 1, by omega⟩, show s ≤ s + M - 1 by omega, show s + M - 1 < s + M by omega, ?_⟩
        exact dist_sq_lower_bound_right_endpoint w hsorted t hM hhi hge hle
    · exact ⟨r, by omega, by omega, OrdCommRing.le_refl _⟩

/-- **Zero-Extra-Load Viterbi DP Exactness Certificate:**
    With arbitrary predecessor costs `pv : Fin kk → R` bounded below by `p_min` (`∀ r, p_min ≤ pv r`),
    suppose `best_win` is the minimum Viterbi cost achieved inside `[s, s + M)`:
      `∀ r ∈ [s, s + M), best_win ≤ (w[r] - t)² + pv[r]`.
    If the in-register window endpoints `w[s]` and `w[s + M - 1]` satisfy:
      1. `s = 0 ∨ (w[s] ≤ t ∧ best_win ≤ (w[s] - t)² + p_min)`, AND
      2. `s + M = kk ∨ (t ≤ w[s + M - 1] ∧ best_win ≤ (w[s + M - 1] - t)² + p_min)`,
    then `best_win` is the **EXACT GLOBAL VITERBI OPTIMUM** across ALL `kk` incoming edges! -/
theorem window_viterbi_exact_certificate {kk : Nat} (w pv : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t p_min best_win : R) {s M : Nat} (hM : 0 < M) (hhi : s + M ≤ kk)
    (hpmin : ∀ r : Fin kk, p_min ≤ pv r)
    (hwin : ∀ r : Fin kk, s ≤ r.val → r.val < s + M → best_win ≤ sq (w r - t) + pv r)
    (hcertL : s = 0 ∨ (w ⟨s, by omega⟩ ≤ t ∧ best_win ≤ sq (w ⟨s, by omega⟩ - t) + p_min))
    (hcertR : s + M = kk ∨ (t ≤ w ⟨s + M - 1, by omega⟩ ∧ best_win ≤ sq (w ⟨s + M - 1, by omega⟩ - t) + p_min)) :
    ∀ r : Fin kk, best_win ≤ sq (w r - t) + pv r := by
  intro r
  by_cases hlt : r.val < s
  · rcases hcertL with hs0 | ⟨hle_t, hle_best⟩
    · omega
    · have hsq := dist_sq_lower_bound_left_endpoint w hsorted t (by omega) hlt hle_t
      exact OrdCommRing.le_trans hle_best (add_le_add hsq (hpmin r))
  · by_cases hge : s + M ≤ r.val
    · rcases hcertR with htop | ⟨hle_t, hle_best⟩
      · omega
      · have hsq := dist_sq_lower_bound_right_endpoint w hsorted t hM hhi hge hle_t
        exact OrdCommRing.le_trans hle_best (add_le_add hsq (hpmin r))
    · exact hwin r (by omega) (by omega)

/-- **Exact Viterbi Excess-Error Bound for Bracketing Windows:**
    Whenever the pruned window `[s, s + M)` brackets `t` (`(s = 0 ∨ w[s] ≤ t)` and
    `(s + M = kk ∨ t ≤ w[s + M - 1])`), and predecessor costs lie in `[p_min, p_max]`,
    the pruned window minimum `best_win` exceeds the exact global Viterbi optimum by AT MOST
    `p_max - p_min` (the predecessor cost oscillation `osc(prev)`):
      `∀ r : Fin kk, best_win - ((w[r] - t)² + pv[r]) ≤ p_max - p_min`! -/
theorem window_viterbi_excess_error_bound {kk : Nat} (w pv : Fin kk → R)
    (hsorted : ∀ i j : Fin kk, i.val ≤ j.val → w i ≤ w j)
    (t p_min p_max best_win : R) {s M : Nat} (hM : 0 < M) (hhi : s + M ≤ kk)
    (hpmin : ∀ r : Fin kk, p_min ≤ pv r)
    (hpmax : ∀ r : Fin kk, pv r ≤ p_max)
    (hwin : ∀ r : Fin kk, s ≤ r.val → r.val < s + M → best_win ≤ sq (w r - t) + pv r)
    (hleft : s = 0 ∨ w ⟨s, by omega⟩ ≤ t)
    (hright : s + M = kk ∨ t ≤ w ⟨s + M - 1, by omega⟩) :
    ∀ r : Fin kk, best_win - (sq (w r - t) + pv r) ≤ p_max - p_min := by
  intro r
  rcases window_contains_global_1d_nearest w hsorted t hM hhi hleft hright r with
    ⟨r', hr'lo, hr'hi, hsq⟩
  have h1 : best_win ≤ sq (w r' - t) + pv r' := hwin r' hr'lo hr'hi
  have h2 : sq (w r' - t) + pv r' ≤ sq (w r - t) + p_max := add_le_add hsq (hpmax r')
  have h3 : best_win ≤ sq (w r - t) + p_max := OrdCommRing.le_trans h1 h2
  have h4 : sq (w r - t) + p_min ≤ sq (w r - t) + pv r := OrdCommRing.add_le_add_left (hpmin r) _
  -- best_win - (sq + pv) ≤ (sq + p_max) - (sq + p_min) = p_max - p_min
  have h5 : best_win - (sq (w r - t) + pv r) ≤ (sq (w r - t) + p_max) - (sq (w r - t) + p_min) :=
    OrdCommRing.le_trans (sub_le_sub_right h3 _) (sub_le_sub_left h4 _)
  have hcancel : (sq (w r - t) + p_max) - (sq (w r - t) + p_min) = p_max - p_min := by
    let q := sq (w r - t)
    show (q + p_max) - (q + p_min) = p_max - p_min
    rw [OrdCommRing.sub_eq_add_neg, OrdCommRing.sub_eq_add_neg]
    have hneg_add : ∀ x y : R, -(x + y) = (-x) + (-y) := by
      intro x y
      have hz : (x + y) + ((-x) + (-y)) = 0 := by
        rw [OrdCommRing.add_assoc x y, ← OrdCommRing.add_assoc y (-x) (-y),
            OrdCommRing.add_comm y (-x), OrdCommRing.add_assoc (-x) y (-y),
            OrdCommRing.add_neg, add_zero_r, OrdCommRing.add_neg]
      have hsub := congrArg (fun z => -(x + y) + z) hz
      rw [← OrdCommRing.add_assoc, OrdCommRing.add_comm (-(x + y)) (x + y),
          OrdCommRing.add_neg, OrdCommRing.zero_add, add_zero_r] at hsub
      exact hsub.symm
    rw [hneg_add, OrdCommRing.add_comm q p_max, OrdCommRing.add_assoc,
        ← OrdCommRing.add_assoc q (-q),
        OrdCommRing.add_neg, OrdCommRing.zero_add]
  rw [hcancel] at h5
  exact h5

end DistanceBounds

end BentoSpec1.PullQuantile
