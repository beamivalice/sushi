import Std

/- Exact weights for src/spec/commit.zig:1614-1667 (59d2d65db).
   Conditional on the actual filtered rows, with ideal independent draws.
   All rows use denominator D. Only branch masses are divided, exactly. -/
namespace SpecRejectionSampling

variable {v D : Nat}
abbrev Token (v : Nat) := Fin v
abbrev Row (v : Nat) := Token v → Nat

def total (f : Row v) := ((List.finRange v).map f).sum

structure Law (v D : Nat) where
  w : Row v
  normalized : total w = D
  positive : 0 < D

private theorem splitSum (xs : List (Token v)) (f g : Row v) :
    (xs.map (fun i => f i + g i)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem total_add (f g : Row v) :
    total (fun i => f i + g i) = total f + total g := splitSum _ f g

-- min(p,q)/q = min(1,p/q) on positive support. 0/1 off support.
def ratio (p q : Nat) := (min p q, max q 1)
def kept (p q : Nat) := q * (ratio p q).1 / (ratio p q).2

theorem ratio_cases (p q : Nat) (h : 0 < q) :
    ratio p q = if p < q then (p,q) else (q,q) := by
  unfold ratio
  split <;> simp only [Prod.mk.injEq] <;> omega

theorem ratio_valid (p q : Nat) :
    0 < (ratio p q).2 ∧ (ratio p q).1 ≤ (ratio p q).2 := by
  simp only [ratio]; omega

theorem kept_eq (p q : Nat) : kept p q = min p q := by
  by_cases h : q = 0
  · simp [h, kept]
  · have hq : 0 < q := by omega
    simp only [kept, ratio, Nat.max_eq_left hq, Nat.mul_div_cancel_left _ hq]

theorem keep_cross (p q : Nat) :
    kept p q * (ratio p q).2 = q * (ratio p q).1 := by
  rw [kept_eq, Nat.mul_comm q]
  by_cases h : q = 0
  · simp [ratio, h]
  · simp only [ratio, Nat.max_eq_left (show 1 ≤ q by omega)]

-- src/spec/commit.zig:1653, for positive denominators and midpoint draws.
theorem division_free (u n p q : Nat) (hu : 0 < u) (hn : u ≤ n) (hq : 0 < q) :
    (u * (ratio p q).2 ≤ n * (ratio p q).1) ↔ (0 < p ∧ u * q ≤ n * p) := by
  rw [ratio_cases p q hq]
  split
  · simp only
    have := Nat.mul_pos hu hq
    constructor
    · intro h
      refine ⟨?_, h⟩
      apply Classical.byContradiction
      intro hz
      rw [show p = 0 by omega, Nat.mul_zero] at h
      omega
    · exact And.right
  · have hqp : q ≤ p := by omega
    exact iff_of_true (Nat.mul_le_mul_right q hn)
      ⟨by omega, Nat.mul_le_mul hn hqp⟩

variable (p q : Law v D)
def accepted : Row v := fun i => kept (p.w i) (q.w i)
def reject : Row v := fun i => q.w i - p.w i
def residual : Row v := fun i => p.w i - q.w i
def Z := total (residual p q)
def R := total (reject p q)

theorem target_split (i : Token v) :
    accepted p q i + residual p q i = p.w i := by
  unfold accepted residual; rw [kept_eq]; omega

theorem proposal_split (i : Token v) :
    accepted p q i + reject p q i = q.w i := by
  unfold accepted reject; rw [kept_eq]; omega

theorem target_total : total (accepted p q) + Z p q = D := by
  unfold Z
  rw [← total_add, funext (target_split p q), p.normalized]

theorem proposal_total : total (accepted p q) + R p q = D := by
  unfold R
  rw [← total_add, funext (proposal_split p q), q.normalized]

theorem rejection_equals_Z : R p q = Z p q := by
  have := target_total p q
  have := proposal_total p q
  omega

private theorem member_le (xs : List (Token v)) (f : Row v) (i : Token v)
    (hi : i ∈ xs) : f i ≤ (xs.map f).sum := by
  induction xs with
  | nil => simp at hi
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hi with rfl | h
    · omega
    · have := ih h; omega

theorem le_total (f : Row v) (i : Token v) : f i ≤ total f :=
  member_le _ f i (by simp)

theorem reject_has_normalizer (i : Token v) (h : p.w i < q.w i) : 0 < Z p q := by
  rw [← rejection_equals_Z]
  have := le_total (reject p q) i
  unfold R
  unfold reject at *
  omega

theorem zero_iff : Z p q = 0 ↔ p.w = q.w := by
  constructor
  · intro h
    funext i
    have a := le_total (residual p q) i
    have b := le_total (reject p q) i
    rw [show total (residual p q) = 0 from h] at a
    rw [show total (reject p q) = 0 from (rejection_equals_Z p q).trans h] at b
    unfold residual at a
    unfold reject at b
    omega
  · intro h
    unfold Z residual
    simp [h, total]
    generalize List.finRange v = xs
    induction xs <;> simp_all

-- R/D times residual(i)/Z. At Z=0 even a fallback draw from P has zero mass.
def correction (i : Token v) :=
  if Z p q = 0 then R p q * p.w i / D else R p q * residual p q i / Z p q

theorem correction_exact (i : Token v) : correction p q i = residual p q i := by
  unfold correction
  rw [rejection_equals_Z]
  split
  · rename_i h
    have := (zero_iff p q).mp h
    simp [h, residual, this]
  · exact Nat.mul_div_cancel_left _ (by omega)

def output : Row v := fun i => accepted p q i + correction p q i

theorem distribution_preservation : output p q = p.w := by
  funext i
  unfold output
  rw [correction_exact, target_split]

theorem normalized_output : total (output p q) = D := by
  rw [distribution_preservation, p.normalized]

theorem absent_proposal (i : Token v) (h : q.w i = 0) :
    accepted p q i = 0 ∧ correction p q i = p.w i := by
  simp [accepted, kept_eq, correction_exact, residual, h]

theorem absent_target (i : Token v) (h : p.w i = 0) :
    accepted p q i = 0 ∧ correction p q i = 0 := by
  simp [accepted, kept_eq, correction_exact, residual, h]

theorem identical_rows : R p p = 0 ∧ accepted p p = p.w := by
  rw [rejection_equals_Z]
  exact ⟨(zero_iff p p).mpr rfl, by funext i; simp [accepted, kept_eq]⟩

-- src/spec/commit.zig:1652-1666. A cylinder of length n has denominator D^n.
-- On rejection a new block starts at the corrected history. At zero remaining
-- drafts the target bonus is drawn, then the next block starts.
abbrev Model (v D : Nat) := List (Token v) → Law v D

def serial (P : Model v D) (h : List (Token v)) : List (Token v) → Nat
  | [] => 1
  | x :: xs => (P h).w x * serial P (h ++ [x]) xs

def chain (P Q : Model v D) (K left : Nat) (h : List (Token v)) : List (Token v) → Nat
  | [] => 1
  | x :: xs =>
    if left = 0 then (P h).w x * chain P Q K K (h ++ [x]) xs
    else accepted (P h) (Q h) x * chain P Q K (left-1) (h ++ [x]) xs +
         correction (P h) (Q h) x * chain P Q K K (h ++ [x]) xs

theorem chain_preservation (P Q : Model v D) (K left : Nat) (h xs : List (Token v)) :
    chain P Q K left h xs = serial P h xs := by
  induction xs generalizing h left with
  | nil => rfl
  | cons x xs ih =>
    simp only [chain, serial, ih, ← Nat.add_mul, correction_exact, target_split, ite_self]

theorem drafts_and_bonus (P Q : Model v D) (h xs : List (Token v)) (b : Token v) :
    chain P Q xs.length xs.length h (xs ++ [b]) =
      serial P h xs * (P (h ++ xs)).w b := by
  rw [chain_preservation]
  induction xs generalizing h with
  | nil => simp [serial]
  | cons x xs ih => simp [serial, ih, Nat.mul_assoc]

-- src/spec/types.zig:227-229. Exact decimal floor, before f32 rounding.
def flooredRatio (p q D : Nat) :=
  ratio (p * 10^12) (max (q * 10^12) D)

theorem tiny_equal_clamped :
    ratio 1 1 = (1,1) ∧ flooredRatio 1 1 (2 * 10^12) = (10^12, 2 * 10^12) := by
  decide

-- src/spec/commit.zig:1282,1531. Return a numerator over D², keeping
-- fractional branch mass even when it is smaller than a single weight.
def withFallback (i : Token v) :=
  accepted p q i * D +
    if Z p q * 10^12 ≤ D then R p q * p.w i else correction p q i * D

theorem fallback_safe (i : Token v) (h : Z p q = 0 ∨ D < Z p q * 10^12) :
    withFallback p q i = p.w i * D := by
  unfold withFallback
  split
  · have hz : Z p q = 0 := by omega
    have he := (zero_iff p q).mp hz
    simp [rejection_equals_Z, hz, accepted, kept_eq, he]
  · rw [← Nat.add_mul, correction_exact, target_split]

private def rare : Law 2 2000000000000 where
  w i := if i.val = 0 then 1 else 1999999999999
  normalized := by decide
  positive := by decide

private def copied : Law 2 2000000000000 where
  w i := if i.val = 0 then 0 else 2000000000000
  normalized := by decide
  positive := by decide

theorem fallback_bias :
    Z rare copied = 1 ∧ withFallback rare copied 0 = 1 ∧
    output rare copied 0 * 2000000000000 = 2000000000000 := by decide

-- src/spec/commit.zig:208-211,1652-1653. 23-bit midpoint grid.
theorem midpoint_gap (bits : Nat) (hb : bits < 2^23) :
    0 < 2 * bits + 1 ∧ 2 * bits + 1 < 2^24 ∧
    ¬ ((2 * bits + 1) * 2^25 ≤ 2^24 * 1) := by omega

-- src/spec/commit.zig:945-950 vs src/sampler.zig:1815-1841.
-- Equal three-way logits. Units are 2^-25, the f32 spacing near 1/3.
theorem nucleus_boundary :
    let t := 11184811
    2^25 < t * 3 ∧ t * 3 < 2 * 2^25 ∧
    (2 * 2^25 + 3) / 6 = t ∧ ¬ ((2 * 2^25 + 3) / 6 < t) := by decide

end SpecRejectionSampling
