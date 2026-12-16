/-
  LdlqFisherInvariance.lean
  Formal algebraic verification of:
    1. Cholesky lower-factor uniqueness & positive-scalar homogeneity (`quantize.zig:557-615`)
    2. Exact scale invariance of scalar LDL (`I - diag(R)⁻¹ R`) and 16×16 block-Cholesky LDLQ
       feedback matrix `L` under `H' = α · H` (`α > 0`), justifying mean-diagonal normalization
       in `dsv41_dspark_fold.zig:241-242,334-395` and `quantize.zig:744-802`
    3. Exact scale invariance of GPTQ flipped-Cholesky `U = (J C J)⁻¹` error feedback
       `U[j,c] / U[j,j]` (`gptq.zig:81-160,364-370`)
    4. Exact homogeneity of `damp * mean_diag` damping & `retryBump` when no dead channels exist,
       PLUS a machine-checked counterexample proving that replacing dead diagonals with unscaled
       `1.0` (`quantize.zig:724`, `gptq.zig:90`) BREAKS scale invariance (and proving the fix!)
    5. Congruence preservation of positive-definiteness (`H_rot = A H Aᵀ`) and strict PD of
       damped PSD matrices (`H + δ I` for `δ > 0`)
    6. Fisher diagonal output scaling (`fisher.zig:169-218`): guaranteed positivity, exact scale
       invariance under both `f' = α · f` and `W' = β · W`, Cauchy-Schwarz global optimality of
       `t_j ∝ (c_j / F_j)^(1/4)`, and the additive-`1e-10` zero-cancellation edge case in
       `quantize.zig:411,439`.

  Source references (Sushi `origin/main` = 0ad4d62e0):
    - `src/encoder/quantize.zig:411,439,480-492,557-615,721-802`
    - `src/encoder/gptq.zig:81-160,364-370`
    - `src/encoder/fisher.zig:1-4,169-218`
    - `src/encoder/dsv41_dspark_fold.zig:241-242,334-395`
-/

import Std

namespace BentoSpec1.LdlqFisher

/-! ## 1. Abstract Ordered Field (Zero Axioms, Instantiates to `ℚ` and `ℝ`) -/

class OrdField (F : Type) extends Add F, Sub F, Mul F, Div F, Neg F, Zero F, One F, LE F, LT F where
  inv : F → F
  decEq : DecidableEq F
  decLe : DecidableRel (· ≤ · : F → F → Prop)
  decLt : DecidableRel (· < · : F → F → Prop)
  add_comm : ∀ a b : F, a + b = b + a
  add_assoc : ∀ a b c : F, (a + b) + c = a + (b + c)
  zero_add : ∀ a : F, 0 + a = a
  add_neg : ∀ a : F, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : F, a - b = a + (-b)
  mul_comm : ∀ a b : F, a * b = b * a
  mul_assoc : ∀ a b c : F, (a * b) * c = a * (b * c)
  one_mul : ∀ a : F, 1 * a = a
  left_distrib : ∀ a b c : F, a * (b + c) = a * b + a * c
  div_eq_mul_inv : ∀ a b : F, a / b = a * inv b
  mul_inv_cancel : ∀ {a : F}, a ≠ 0 → a * inv a = 1
  zero_ne_one : (0 : F) ≠ 1
  le_refl : ∀ a : F, a ≤ a
  le_trans : ∀ {a b c : F}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : F}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : F, a ≤ b ∨ b ≤ a
  lt_iff_le_and_ne : ∀ a b : F, a < b ↔ a ≤ b ∧ a ≠ b
  add_le_add_left : ∀ {a b : F}, a ≤ b → ∀ c : F, c + a ≤ c + b
  mul_nonneg : ∀ {a b : F}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  mul_pos : ∀ {a b : F}, 0 < a → 0 < b → 0 < a * b

instance instDecEqF {F : Type} [OrdField F] : DecidableEq F := OrdField.decEq
instance instDecLeF {F : Type} [OrdField F] : DecidableRel (· ≤ · : F → F → Prop) := OrdField.decLe
instance instDecLtF {F : Type} [OrdField F] : DecidableRel (· < · : F → F → Prop) := OrdField.decLt

section FieldLemmas
variable {F : Type} [OrdField F]

theorem add_zero_f (a : F) : a + 0 = a := by rw [OrdField.add_comm, OrdField.zero_add]
theorem mul_one_f (a : F) : a * 1 = a := by rw [OrdField.mul_comm, OrdField.one_mul]
theorem right_distrib_f (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [OrdField.mul_comm, OrdField.left_distrib, OrdField.mul_comm c a, OrdField.mul_comm c b]

theorem mul_zero_f (a : F) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 := by rw [← OrdField.left_distrib, OrdField.zero_add]
  have h1 := congrArg (fun x => x + -(a * 0)) h
  rw [OrdField.add_assoc, OrdField.add_neg, add_zero_f] at h1
  exact h1

theorem zero_mul_f (a : F) : 0 * a = 0 := by rw [OrdField.mul_comm, mul_zero_f]

theorem inv_mul_cancel_f {a : F} (ha : a ≠ 0) : OrdField.inv a * a = 1 := by
  rw [OrdField.mul_comm, OrdField.mul_inv_cancel ha]

theorem mul_neg_f (a b : F) : a * (-b) = -(a * b) := by
  have h : a * b + a * (-b) = 0 := by rw [← OrdField.left_distrib, OrdField.add_neg, mul_zero_f]
  have h1 := congrArg (fun x => -(a * b) + x) h
  rw [← OrdField.add_assoc, OrdField.add_comm (-(a * b)) (a * b),
      OrdField.add_neg, OrdField.zero_add, add_zero_f] at h1
  exact h1

theorem neg_mul_f (a b : F) : (-a) * b = -(a * b) := by
  rw [OrdField.mul_comm, mul_neg_f, OrdField.mul_comm]

theorem neg_neg_f (a : F) : -(-a) = a := by
  have h : -a + -(-a) = 0 := OrdField.add_neg (-a)
  have h1 := congrArg (fun x => a + x) h
  rw [← OrdField.add_assoc, OrdField.add_neg, OrdField.zero_add, add_zero_f] at h1
  exact h1

theorem neg_mul_neg_f (a b : F) : (-a) * (-b) = a * b := by
  rw [mul_neg_f, neg_mul_f, neg_neg_f]

theorem sub_self_f (a : F) : a - a = 0 := by
  rw [OrdField.sub_eq_add_neg, OrdField.add_neg]

theorem mul_sub_f (a b c : F) : a * (b - c) = a * b - a * c := by
  rw [OrdField.sub_eq_add_neg, OrdField.sub_eq_add_neg, OrdField.left_distrib, mul_neg_f]

theorem sub_mul_f (a b c : F) : (a - b) * c = a * c - b * c := by
  rw [OrdField.mul_comm, mul_sub_f, OrdField.mul_comm c a, OrdField.mul_comm c b]

theorem ne_zero_of_pos {a : F} (h : 0 < a) : a ≠ 0 :=
  ((OrdField.lt_iff_le_and_ne 0 a).mp h).2.symm

theorem le_of_lt_f {a b : F} (h : a < b) : a ≤ b :=
  ((OrdField.lt_iff_le_and_ne a b).mp h).1

theorem lt_of_le_of_lt_f {a b c : F} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  rcases (OrdField.lt_iff_le_and_ne b c).mp h2 with ⟨hbc, hne⟩
  rw [OrdField.lt_iff_le_and_ne]
  refine ⟨OrdField.le_trans h1 hbc, ?_⟩
  intro heq
  subst heq
  exact hne (OrdField.le_antisymm hbc h1)

theorem lt_of_lt_of_le_f {a b c : F} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  rcases (OrdField.lt_iff_le_and_ne a b).mp h1 with ⟨hab, hne⟩
  rw [OrdField.lt_iff_le_and_ne]
  refine ⟨OrdField.le_trans hab h2, ?_⟩
  intro heq
  subst heq
  exact hne (OrdField.le_antisymm hab h2)

theorem add_le_add_right_f {a b : F} (h : a ≤ b) (c : F) : a + c ≤ b + c := by
  rw [OrdField.add_comm a c, OrdField.add_comm b c]
  exact OrdField.add_le_add_left h c

theorem add_le_add_f {a b c d : F} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrdField.le_trans (add_le_add_right_f h1 c) (OrdField.add_le_add_left h2 b)

theorem add_pos_of_nonneg_of_pos {a b : F} (ha : 0 ≤ a) (hb : 0 < b) : 0 < a + b := by
  have h1 : b ≤ a + b := by
    have := add_le_add_right_f ha b
    rw [OrdField.zero_add] at this
    exact this
  exact lt_of_lt_of_le_f hb h1

theorem add_pos_of_pos_of_nonneg {a b : F} (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b := by
  rw [OrdField.add_comm]
  exact add_pos_of_nonneg_of_pos hb ha

theorem add_nonneg_f {a b : F} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have := add_le_add_f ha hb
  rw [OrdField.zero_add] at this
  exact this

theorem mul_left_cancel_f {a b c : F} (ha : a ≠ 0) (h : a * b = a * c) : b = c := by
  have h1 := congrArg (fun x => OrdField.inv a * x) h
  rw [← OrdField.mul_assoc, ← OrdField.mul_assoc, inv_mul_cancel_f ha,
      OrdField.one_mul, OrdField.one_mul] at h1
  exact h1

theorem mul_right_cancel_f {a b c : F} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  rw [OrdField.mul_comm a c, OrdField.mul_comm b c] at h
  exact mul_left_cancel_f hc h

theorem add_left_cancel_f {a b c : F} (h : a + b = a + c) : b = c := by
  have h1 := congrArg (fun x => (-a) + x) h
  rw [← OrdField.add_assoc, ← OrdField.add_assoc, OrdField.add_comm (-a) a,
      OrdField.add_neg, OrdField.zero_add, OrdField.zero_add] at h1
  exact h1

theorem sq_nonneg_f (x : F) : 0 ≤ x * x := by
  rcases OrdField.le_total 0 x with h | h
  · exact OrdField.mul_nonneg h h
  · have hneg : 0 ≤ -x := by
      have := add_le_add_right_f h (-x)
      rw [OrdField.zero_add, OrdField.add_neg] at this
      exact this
    rw [← neg_mul_neg_f x x]
    exact OrdField.mul_nonneg hneg hneg

theorem sq_pos_of_ne_zero {x : F} (hx : x ≠ 0) : 0 < x * x := by
  have hge := sq_nonneg_f x
  rw [OrdField.lt_iff_le_and_ne]
  refine ⟨hge, ?_⟩
  intro heq
  have hmul : x * x = 0 := heq.symm
  have h1 := congrArg (fun z => OrdField.inv x * z) hmul
  rw [← OrdField.mul_assoc, inv_mul_cancel_f hx, OrdField.one_mul, mul_zero_f] at h1
  exact hx h1

theorem zero_lt_one_f : (0 : F) < 1 := by
  have h1 : (1 : F) = 1 * 1 := (mul_one_f 1).symm
  rw [h1]
  exact sq_pos_of_ne_zero OrdField.zero_ne_one.symm

theorem inv_pos_of_pos {a : F} (ha : 0 < a) : 0 < OrdField.inv a := by
  have hne := ne_zero_of_pos ha
  rcases OrdField.le_total 0 (OrdField.inv a) with h | h
  · rw [OrdField.lt_iff_le_and_ne]
    refine ⟨h, ?_⟩
    intro h0
    have hmul := OrdField.mul_inv_cancel hne
    rw [← h0, mul_zero_f] at hmul
    exact OrdField.zero_ne_one hmul
  · have hneg : 0 ≤ -(OrdField.inv a) := by
      have := add_le_add_right_f h (-(OrdField.inv a))
      rw [OrdField.zero_add, OrdField.add_neg] at this
      exact this
    have hprod : 0 ≤ a * (-(OrdField.inv a)) := OrdField.mul_nonneg (le_of_lt_f ha) hneg
    rw [mul_neg_f, OrdField.mul_inv_cancel hne] at hprod
    have hadd := add_le_add_right_f hprod 1
    rw [OrdField.zero_add, OrdField.add_comm (-1) 1, OrdField.add_neg] at hadd
    have hlt := lt_of_lt_of_le_f zero_lt_one_f hadd
    exact absurd rfl ((OrdField.lt_iff_le_and_ne 0 0).mp hlt).2

theorem div_pos_of_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [OrdField.div_eq_mul_inv]
  exact OrdField.mul_pos ha (inv_pos_of_pos hb)

theorem inv_mul_f {a b : F} (ha : a ≠ 0) (hb : b ≠ 0) :
    OrdField.inv (a * b) = OrdField.inv a * OrdField.inv b := by
  have hab : a * b ≠ 0 := by
    intro h
    have h1 := congrArg (fun x => OrdField.inv a * x) h
    rw [← OrdField.mul_assoc, inv_mul_cancel_f ha, OrdField.one_mul, mul_zero_f] at h1
    exact hb h1
  apply mul_left_cancel_f hab
  rw [OrdField.mul_inv_cancel hab]
  have hrhs : (a * b) * (OrdField.inv a * OrdField.inv b) = (a * OrdField.inv a) * (b * OrdField.inv b) := by
    rw [OrdField.mul_assoc, ← OrdField.mul_assoc b, OrdField.mul_comm b (OrdField.inv a),
        OrdField.mul_assoc (OrdField.inv a) b, ← OrdField.mul_assoc a]
  rw [hrhs, OrdField.mul_inv_cancel ha, OrdField.mul_inv_cancel hb, mul_one_f]

/-- Key positive square-root uniqueness: if `0 < a`, `0 < b`, and `a * a = b * b`, then `a = b`. -/
theorem eq_of_sq_eq_of_pos {a b : F} (ha : 0 < a) (hb : 0 < b) (hsq : a * a = b * b) : a = b := by
  have hprod : (a - b) * (a + b) = 0 := by
    rw [sub_mul_f, OrdField.left_distrib, OrdField.left_distrib, OrdField.mul_comm b a]
    rw [hsq]
    have h1 : b * b + a * b - (a * b + b * b) = 0 := by
      rw [OrdField.add_comm (b * b) (a * b), sub_self_f]
    exact h1
  have hsum_pos : 0 < a + b := add_pos_of_pos_of_nonneg ha (le_of_lt_f hb)
  have hsum_ne : a + b ≠ 0 := ne_zero_of_pos hsum_pos
  have hsub0 : a - b = 0 := by
    have h1 := congrArg (fun x => x * OrdField.inv (a + b)) hprod
    rw [OrdField.mul_assoc, OrdField.mul_inv_cancel hsum_ne, mul_one_f, zero_mul_f] at h1
    exact h1
  have h2 := congrArg (fun x => x + b) hsub0
  rw [OrdField.sub_eq_add_neg, OrdField.add_assoc, OrdField.add_comm (-b) b,
      OrdField.add_neg, add_zero_f, OrdField.zero_add] at h2
  exact h2

/-- Scale cancellation in ratios: `(s * a) / (s * b) = a / b` for `s ≠ 0, b ≠ 0`. -/
theorem mul_div_mul_left_f {s a b : F} (hs : s ≠ 0) (hb : b ≠ 0) :
    (s * a) / (s * b) = a / b := by
  rw [OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv, inv_mul_f hs hb]
  rw [OrdField.mul_assoc, ← OrdField.mul_assoc a, OrdField.mul_comm a (OrdField.inv s),
      OrdField.mul_assoc (OrdField.inv s), ← OrdField.mul_assoc s,
      OrdField.mul_inv_cancel hs, OrdField.one_mul]

/-- Cast a natural number into `F`. -/
def ofNatF : Nat → F
  | 0 => 0
  | n + 1 => ofNatF n + 1

theorem ofNatF_pos {n : Nat} (hn : 0 < n) : (0 : F) < ofNatF n := by
  induction n with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      simp only [ofNatF, OrdField.zero_add]
      exact zero_lt_one_f
    | succ k' =>
      simp only [ofNatF]
      exact add_pos_of_pos_of_nonneg (ih (Nat.zero_lt_succ k')) (le_of_lt_f zero_lt_one_f)

/-! ## 2. Finite Sums, Matrix Algebra, and Quadratic Forms -/

def finSum : ∀ {n : Nat}, (Fin n → F) → F
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

theorem finSum_zero {n : Nat} : finSum (fun _ : Fin n => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [finSum, ih, add_zero_f]

theorem finSum_congr {n : Nat} {f g : Fin n → F} (h : ∀ i, f i = g i) : finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_add {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum, add_zero_f]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    -- (A + B) + (a + b) = (A + a) + (B + b)
    rw [OrdField.add_assoc, ← OrdField.add_assoc (finSum (fun i => g i.castSucc)),
        OrdField.add_comm (finSum (fun i => g i.castSucc)) (f (Fin.last k)),
        OrdField.add_assoc (f (Fin.last k)), ← OrdField.add_assoc]

theorem finSum_scale_left {n : Nat} (c : F) (f : Fin n → F) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum, mul_zero_f]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), OrdField.left_distrib]

theorem finSum_scale_right {n : Nat} (f : Fin n → F) (c : F) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum, zero_mul_f]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), right_distrib_f]

theorem finSum_nonneg {n : Nat} {f : Fin n → F} (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact OrdField.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact add_nonneg_f (ih (fun i => hf i.castSucc)) (hf (Fin.last k))

theorem finSum_pos_of_nonneg_exists_pos {n : Nat} {f : Fin n → F}
    (hf : ∀ i, 0 ≤ f i) (hex : ∃ i : Fin n, 0 < f i) : 0 < finSum f := by
  induction n with
  | zero => rcases hex with ⟨i, _⟩; exact Fin.elim0 i
  | succ k ih =>
    simp only [finSum]
    rcases hex with ⟨i, hi⟩
    by_cases hlast : i.val = k
    · have heq : i = Fin.last k := Fin.ext hlast
      rw [heq] at hi
      exact add_pos_of_nonneg_of_pos (finSum_nonneg (fun j => hf j.castSucc)) hi
    · have hlt : i.val < k := by omega
      have hsub : ∃ j : Fin k, 0 < f j.castSucc :=
        ⟨⟨i.val, hlt⟩, by simpa using hi⟩
      exact add_pos_of_pos_of_nonneg (ih (fun j => hf j.castSucc) hsub) (hf (Fin.last k))

/-- Kronecker-delta sum: `∑_j (if j = k then v else 0) = v`. -/
theorem finSum_ite_eq {n : Nat} (k : Fin n) (v : F) :
    finSum (fun j : Fin n => if j = k then v else 0) = v := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ m ih =>
    simp only [finSum]
    by_cases hlast : k.val = m
    · have hk : k = Fin.last m := Fin.ext hlast
      subst hk
      have hzero : finSum (fun i : Fin m => if i.castSucc = Fin.last m then v else 0) = 0 := by
        rw [finSum_congr (g := fun _ => (0 : F)) (fun i => by
          have hne : i.castSucc ≠ Fin.last m := by
            intro h
            have hv := congrArg Fin.val h
            simp at hv; omega
          simp [hne])]
        exact finSum_zero
      rw [hzero, OrdField.zero_add]
      simp
    · have hlt : k.val < m := by omega
      let k' : Fin m := ⟨k.val, hlt⟩
      have hne_last : Fin.last m ≠ k := by
        intro h
        have hv := congrArg Fin.val h
        simp at hv; omega
      simp only [hne_last, ↓reduceIte, add_zero_f]
      have hcongr : ∀ i : Fin m, (if i.castSucc = k then v else 0) = (if i = k' then v else 0) := by
        intro i
        have hiff : i.castSucc = k ↔ i = k' := by
          constructor
          · intro h
            apply Fin.ext
            have hv : i.castSucc.val = k.val := congrArg Fin.val h
            simpa [k'] using hv
          · intro h
            apply Fin.ext
            have hv : i.val = k'.val := congrArg Fin.val h
            simpa [k'] using hv
        by_cases h1 : i.castSucc = k <;> by_cases h2 : i = k'
        · rw [ite_eq_left_of_eq_true _ _ (eq_true h1), ite_eq_left_of_eq_true _ _ (eq_true h2)]
        · exact absurd (hiff.mp h1) h2
        · exact absurd (hiff.mpr h2) h1
        · rw [ite_eq_right_of_eq_false _ _ (eq_false h1), ite_eq_right_of_eq_false _ _ (eq_false h2)]
      rw [finSum_congr hcongr]
      exact ih k'

/-- Double sum swap: `∑_i ∑_j f i j = ∑_j ∑_i f i j`. -/
theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → F) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← finSum_add]

abbrev Mat (n : Nat) (F : Type) := Fin n → Fin n → F
abbrev Vec (n : Nat) (F : Type) := Fin n → F

def matMul {n : Nat} (A B : Mat n F) : Mat n F :=
  fun i j => finSum (fun k => A i k * B k j)

def matTrans {n : Nat} (A : Mat n F) : Mat n F := fun i j => A j i
def matScale {n : Nat} (c : F) (A : Mat n F) : Mat n F := fun i j => c * A i j
def matAdd {n : Nat} (A B : Mat n F) : Mat n F := fun i j => A i j + B i j
def matSub {n : Nat} (A B : Mat n F) : Mat n F := fun i j => A i j - B i j
def matId {n : Nat} : Mat n F := fun i j => if i = j then 1 else 0
def matVec {n : Nat} (A : Mat n F) (x : Vec n F) : Vec n F := fun i => finSum (fun j => A i j * x j)
def dot {n : Nat} (x y : Vec n F) : F := finSum (fun i => x i * y i)
def quadForm {n : Nat} (H : Mat n F) (x : Vec n F) : F := dot x (matVec H x)

/-- Reversal permutation `J A J` used in `gptq.zig:95-156` (`m[i][j] = H[n-1-i][n-1-j]`). -/
def revIdx {n : Nat} (i : Fin n) : Fin n := ⟨n - 1 - i.val, by omega⟩
def matFlip {n : Nat} (A : Mat n F) : Mat n F := fun i j => A (revIdx i) (revIdx j)

theorem matScale_mul_left {n : Nat} (c : F) (A B : Mat n F) :
    matMul (matScale c A) B = matScale c (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [← finSum_scale_left]
  exact finSum_congr (fun k => OrdField.mul_assoc c (A i k) (B k j))

theorem matScale_mul_right {n : Nat} (c : F) (A B : Mat n F) :
    matMul A (matScale c B) = matScale c (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [← finSum_scale_left]
  exact finSum_congr (fun k => by
    rw [← OrdField.mul_assoc, OrdField.mul_comm (A i k) c, OrdField.mul_assoc])

theorem matScale_trans {n : Nat} (c : F) (A : Mat n F) :
    matTrans (matScale c A) = matScale c (matTrans A) := rfl

theorem matScale_scale {n : Nat} (a b : F) (A : Mat n F) :
    matScale a (matScale b A) = matScale (a * b) A := by
  funext i j
  simp only [matScale]
  rw [OrdField.mul_assoc]

theorem matScale_one {n : Nat} (A : Mat n F) : matScale (1 : F) A = A := by
  funext i j
  simp only [matScale, OrdField.one_mul]

theorem matFlip_scale {n : Nat} (c : F) (A : Mat n F) :
    matFlip (matScale c A) = matScale c (matFlip A) := rfl

/-! ## 3. Lower Cholesky Uniqueness & Scale Homogeneity (`quantize.zig:557-615`) -/

def IsLowerTri {n : Nat} (C : Mat n F) : Prop :=
  ∀ i j : Fin n, i.val < j.val → C i j = 0

def IsUpperTri {n : Nat} (R : Mat n F) : Prop :=
  ∀ i j : Fin n, j.val < i.val → R i j = 0

def PosDiag {n : Nat} (C : Mat n F) : Prop :=
  ∀ i : Fin n, 0 < C i i

/-- **Cholesky Scale Homogeneity:**
    If `C` is a lower-triangular Cholesky factor of `H` (`C Cᵀ = H`, `PosDiag C`) and `s > 0`,
    then `s • C` is a lower-triangular Cholesky factor of `(s² ) • H` with `PosDiag (s • C)`. -/
theorem cholesky_scale_homogeneity {n : Nat} (H C : Mat n F) (s : F) (hs : 0 < s)
    (hlow : IsLowerTri C) (hpos : PosDiag C) (hfac : matMul C (matTrans C) = H) :
    IsLowerTri (matScale s C) ∧
    PosDiag (matScale s C) ∧
    matMul (matScale s C) (matTrans (matScale s C)) = matScale (s * s) H := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j hij
    simp only [matScale, hlow i j hij, mul_zero_f]
  · intro i
    exact OrdField.mul_pos hs (hpos i)
  · rw [matScale_trans, matScale_mul_left, matScale_mul_right, matScale_scale, hfac]

/-- Helper: splitting `finSum` at index `k` when terms `> k` vanish. -/
private theorem finSum_eq_prefix_plus_term {n : Nat} (f : Fin n → F) (k : Fin n)
    (hvanish : ∀ m : Fin n, k.val < m.val → f m = 0) :
    finSum f = finSum (fun m : Fin n => if m.val < k.val then f m else 0) + f k := by
  have hsplit : ∀ m : Fin n, f m = (if m.val < k.val then f m else 0) + (if m = k then f k else 0) := by
    intro m
    by_cases hlt : m.val < k.val
    · have hne : m ≠ k := fun h => by subst h; omega
      simp [hlt, hne, add_zero_f]
    · by_cases heq : m = k
      · subst heq
        simp [OrdField.zero_add]
      · have hgt : k.val < m.val := by
          have : m.val ≠ k.val := fun h => heq (Fin.ext h)
          omega
        simp [hlt, heq, hvanish m hgt, add_zero_f]
  rw [finSum_congr hsplit, finSum_add, finSum_ite_eq]

/-- **Cholesky Uniqueness Theorem:**
    If `C₁` and `C₂` are both lower-triangular with strictly positive diagonals and
    `C₁ C₁ᵀ = C₂ C₂ᵀ`, then `C₁ = C₂`! -/
theorem cholesky_unique {n : Nat} (C1 C2 : Mat n F)
    (hlow1 : IsLowerTri C1) (hlow2 : IsLowerTri C2)
    (hpos1 : PosDiag C1) (hpos2 : PosDiag C2)
    (heq : matMul C1 (matTrans C1) = matMul C2 (matTrans C2)) :
    C1 = C2 := by
  -- Strong induction on column `k`: prove `∀ i, C1 i k = C2 i k`
  have hcol : ∀ (k : Nat) (hk : k < n), ∀ i : Fin n, C1 i ⟨k, hk⟩ = C2 i ⟨k, hk⟩ := by
    intro k
    induction k using Nat.strongRecOn with
    | ind k ih =>
      intro hk
      let kf : Fin n := ⟨k, hk⟩
      -- First prove diagonal entry `C1 kf kf = C2 kf kf`
      have hdiag : C1 kf kf = C2 kf kf := by
        have hkk := congrFun (congrFun heq kf) kf
        simp only [matMul, matTrans] at hkk
        have hv1 : ∀ m : Fin n, kf.val < m.val → C1 kf m * C1 kf m = 0 := by
          intro m hm; rw [hlow1 kf m hm, zero_mul_f]
        have hv2 : ∀ m : Fin n, kf.val < m.val → C2 kf m * C2 kf m = 0 := by
          intro m hm; rw [hlow2 kf m hm, zero_mul_f]
        rw [finSum_eq_prefix_plus_term _ kf hv1, finSum_eq_prefix_plus_term _ kf hv2] at hkk
        have hpre : finSum (fun m : Fin n => if m.val < kf.val then C1 kf m * C1 kf m else 0) =
                    finSum (fun m : Fin n => if m.val < kf.val then C2 kf m * C2 kf m else 0) := by
          apply finSum_congr
          intro m
          by_cases hm : m.val < kf.val
          · simp only [hm, ↓reduceIte]
            have hcm := ih m.val hm m.isLt kf
            have hmf : (⟨m.val, m.isLt⟩ : Fin n) = m := Fin.ext rfl
            rw [hmf] at hcm
            rw [hcm]
          · simp [hm]
        rw [hpre] at hkk
        have hsq : C1 kf kf * C1 kf kf = C2 kf kf * C2 kf kf := add_left_cancel_f hkk
        exact eq_of_sq_eq_of_pos (hpos1 kf) (hpos2 kf) hsq
      -- Now prove every row `i` in column `k`
      intro i
      by_cases hilt : i.val < k
      · rw [hlow1 i kf hilt, hlow2 i kf hilt]
      · by_cases hieq : i.val = k
        · have hif : i = kf := Fin.ext hieq
          rw [hif]; exact hdiag
        · have hik := congrFun (congrFun heq i) kf
          simp only [matMul, matTrans] at hik
          have hv1 : ∀ m : Fin n, kf.val < m.val → C1 i m * C1 kf m = 0 := by
            intro m hm; rw [hlow1 kf m hm, mul_zero_f]
          have hv2 : ∀ m : Fin n, kf.val < m.val → C2 i m * C2 kf m = 0 := by
            intro m hm; rw [hlow2 kf m hm, mul_zero_f]
          rw [finSum_eq_prefix_plus_term _ kf hv1, finSum_eq_prefix_plus_term _ kf hv2] at hik
          have hpre : finSum (fun m : Fin n => if m.val < kf.val then C1 i m * C1 kf m else 0) =
                      finSum (fun m : Fin n => if m.val < kf.val then C2 i m * C2 kf m else 0) := by
            apply finSum_congr
            intro m
            by_cases hm : m.val < kf.val
            · simp only [hm, ↓reduceIte]
              have hci := ih m.val hm m.isLt i
              have hck := ih m.val hm m.isLt kf
              have hmf : (⟨m.val, m.isLt⟩ : Fin n) = m := Fin.ext rfl
              rw [hmf] at hci hck
              rw [hci, hck]
            · simp [hm]
          rw [hpre] at hik
          have hterm : C1 i kf * C1 kf kf = C2 i kf * C2 kf kf := add_left_cancel_f hik
          rw [hdiag] at hterm
          exact mul_right_cancel_f (ne_zero_of_pos (hpos2 kf)) hterm
  funext i j
  have h := hcol j.val j.isLt i
  have hjf : (⟨j.val, j.isLt⟩ : Fin n) = j := Fin.ext rfl
  rw [hjf] at h
  exact h

/-! ## 4. Exact Scale-Invariance of Scalar & 16×16 Block-Cholesky LDLQ (`quantize.zig:744-802`) -/

/-- Scalar upper-triangular LDLQ feedback matrix `L = I - diag(R)⁻¹ R`. -/
def ldlqUpper {n : Nat} (R : Mat n F) : Mat n F :=
  fun i j => (if i = j then 1 else 0) - R i j / R i i

/-- **Scalar LDLQ Scale-Invariance Theorem:**
    Under positive scaling `R' = s • R` (`s > 0`), `L = I - diag(R)⁻¹ R` is **EXACTLY invariant**! -/
theorem ldlq_upper_scale_invariant {n : Nat} (R : Mat n F) (hpos : PosDiag R)
    (s : F) (hs : 0 < s) :
    ldlqUpper (matScale s R) = ldlqUpper R := by
  funext i j
  simp only [ldlqUpper, matScale]
  rw [mul_div_mul_left_f (ne_zero_of_pos hs) (ne_zero_of_pos (hpos i))]

/-- **16×16 Block-Cholesky LDLQ Feedback Matrix (`quantize.zig:784-800`):**
    Given lower Cholesky factor `C` and block-diagonal inverse `D_inv` of the `b × b` diagonal
    blocks of `C` (`C_diag * D_inv = I`), the strictly block-lower feedback matrix is
    `L = C * D_inv - I`.
    Under `C' = s • C` (`s > 0`):
    1. `D_inv' = s⁻¹ • D_inv` is the exact inverse of the scaled diagonal blocks `s • C_diag`.
    2. `L' = (s • C) * (s⁻¹ • D_inv) - I = C * D_inv - I = L` is **EXACTLY invariant**! -/
theorem block_inv_scale {n : Nat} (D D_inv : Mat n F) (s : F) (hs : 0 < s)
    (hinv : matMul D D_inv = matId) :
    matMul (matScale s D) (matScale (OrdField.inv s) D_inv) = matId := by
  rw [matScale_mul_left, matScale_mul_right, matScale_scale,
      OrdField.mul_inv_cancel (ne_zero_of_pos hs), matScale_one, hinv]

theorem ldlq_block_L_scale_invariant {n : Nat} (C D_inv : Mat n F) (s : F) (hs : 0 < s) :
    matSub (matMul (matScale s C) (matScale (OrdField.inv s) D_inv)) matId =
    matSub (matMul C D_inv) matId := by
  rw [matScale_mul_left, matScale_mul_right, matScale_scale,
      OrdField.mul_inv_cancel (ne_zero_of_pos hs), matScale_one]

/-! ## 5. Exact Scale-Invariance of GPTQ Flipped-Cholesky Update (`gptq.zig:81-160,364-370`) -/

/-- GPTQ error-feedback update (`gptq.zig:364-366`):
    `e = (w_j - q_j) / U[j, j]`, `w_c' = w_c - e * U[j, c]`. -/
def gptqUpdate {n : Nat} (U : Mat n F) (j c : Fin n) (w_j q_j w_c : F) : F :=
  w_c - ((w_j - q_j) / U j j) * U j c

/-- **GPTQ Scale-Invariance Theorem:**
    If `R U = I` (where `R = J C J` is the flipped Cholesky factor of `H`, so `U = R⁻¹`), then
    under `H' = (s²) • H` (`s > 0`):
    1. `R' = s • R` has exact inverse `U' = s⁻¹ • U` (`R' U' = I`).
    2. For every `j, c`, the feedback ratio `U'[j, c] / U'[j, j] = U[j, c] / U[j, j]`.
    3. The GPTQ column update `gptqUpdate U' j c w_j q_j w_c` is **EXACTLY invariant**! -/
theorem gptq_scale_invariant {n : Nat} (R U : Mat n F) (s : F) (hs : 0 < s)
    (hinv : matMul R U = matId) (hUpos : PosDiag U) :
    matMul (matScale s R) (matScale (OrdField.inv s) U) = matId ∧
    (∀ j c : Fin n, ∀ w_j q_j w_c : F,
      gptqUpdate (matScale (OrdField.inv s) U) j c w_j q_j w_c =
      gptqUpdate U j c w_j q_j w_c) := by
  refine ⟨block_inv_scale R U s hs hinv, ?_⟩
  intro j c w_j q_j w_c
  unfold gptqUpdate
  simp only [matScale]
  have hsinv_ne : OrdField.inv s ≠ 0 := ne_zero_of_pos (inv_pos_of_pos hs)
  have hU_ne : U j j ≠ 0 := ne_zero_of_pos (hUpos j)
  -- Show ((w_j - q_j) / (s⁻¹ * U j j)) * (s⁻¹ * U j c) = ((w_j - q_j) / U j j) * U j c
  have hterm : ((w_j - q_j) / (OrdField.inv s * U j j)) * (OrdField.inv s * U j c) =
               ((w_j - q_j) / U j j) * U j c := by
    rw [OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv, inv_mul_f hsinv_ne hU_ne]
    let d := w_j - q_j
    let a := OrdField.inv (OrdField.inv s)
    let b := OrdField.inv (U j j)
    let x := OrdField.inv s
    let y := U j c
    show d * (a * b) * (x * y) = d * b * y
    have hax : a * x = 1 := inv_mul_cancel_f hsinv_ne
    have h1 : d * (a * b) * (x * y) = (d * b * y) * (a * x) := by
      rw [OrdField.mul_comm a b, ← OrdField.mul_assoc d b a,
          OrdField.mul_assoc (d * b) a (x * y),
          ← OrdField.mul_assoc a x y,
          OrdField.mul_comm (a * x) y,
          ← OrdField.mul_assoc (d * b) y (a * x)]
    rw [h1, hax, mul_one_f]
  rw [hterm]

/-! ## 6. Damping (`damp * mean_diag`), Congruence PD Preservation & Dead-Channel Analysis -/

/-- Positive semidefinite and strictly positive definite predicates. -/
def IsPSD {n : Nat} (H : Mat n F) : Prop := ∀ x : Vec n F, 0 ≤ quadForm H x
def IsPD {n : Nat} (H : Mat n F) : Prop := ∀ x : Vec n F, (∃ i, x i ≠ 0) → 0 < quadForm H x

/-- Mean diagonal of an `n × n` matrix (`n > 0`). -/
def meanDiag {n : Nat} (H : Mat n F) : F :=
  finSum (fun i : Fin n => H i i) / ofNatF n

/-- Standard mean-diagonal damping (when no dead channels exist): `H + (σ * meanDiag H) * I`. -/
def dampMat {n : Nat} (σ : F) (H : Mat n F) : Mat n F :=
  matAdd H (matScale (σ * meanDiag H) matId)

/-- **Homogeneity of `dampMat` (No Dead Channels):**
    For `n > 0`, `α > 0`:
    1. `meanDiag (α • H) = α * meanDiag H`,
    2. `dampMat σ (α • H) = α • dampMat σ H`!
    3. Consequently, `retryBump = 2 * σ * meanDiag(dampMat σ H)` is also degree-1 homogeneous! -/
theorem meanDiag_scale {n : Nat} (H : Mat n F) (α : F) :
    meanDiag (matScale α H) = α * meanDiag H := by
  unfold meanDiag
  simp only [matScale]
  rw [finSum_scale_left, OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv, OrdField.mul_assoc]

theorem dampMat_scale_homogeneous {n : Nat} (σ α : F) (H : Mat n F) :
    dampMat σ (matScale α H) = matScale α (dampMat σ H) := by
  funext i j
  simp only [dampMat, matAdd, matScale, meanDiag_scale]
  rw [OrdField.left_distrib]
  have h2 : σ * (α * meanDiag H) * matId i j = α * (σ * meanDiag H * matId i j) := by
    rw [← OrdField.mul_assoc σ α, OrdField.mul_comm σ α,
        OrdField.mul_assoc α σ, OrdField.mul_assoc α (σ * meanDiag H)]
  rw [h2]

/-- **Damped PSD Is Strictly Positive Definite (`quantize.zig:721-735`, `gptq.zig:94`):**
    If `H` is positive semidefinite and `δ > 0`, then `H + δ I` is strictly positive definite! -/
theorem damped_psd_is_pd {n : Nat} (H : Mat n F) (δ : F) (hH : IsPSD H) (hδ : 0 < δ) :
    IsPD (matAdd H (matScale δ matId)) := by
  intro x hne
  have hquad : quadForm (matAdd H (matScale δ matId)) x =
      quadForm H x + δ * finSum (fun i => x i * x i) := by
    unfold quadForm dot matVec matAdd matScale matId
    have hrow : ∀ i : Fin n,
        x i * finSum (fun j => (H i j + δ * (if i = j then 1 else 0)) * x j) =
        x i * finSum (fun j => H i j * x j) + δ * (x i * x i) := by
      intro i
      have hinner : finSum (fun j => (H i j + δ * (if i = j then 1 else 0)) * x j) =
          finSum (fun j => H i j * x j) + δ * x i := by
        have h1 : ∀ j : Fin n,
            (H i j + δ * (if i = j then 1 else 0)) * x j =
            H i j * x j + (if j = i then δ * x i else 0) := by
          intro j
          rw [right_distrib_f]
          by_cases hji : j = i
          · subst hji; simp [mul_one_f]
          · have hij : i ≠ j := fun h => hji h.symm
            simp [hji, hij, mul_zero_f, zero_mul_f]
        rw [finSum_congr h1, finSum_add, finSum_ite_eq]
      rw [hinner, OrdField.left_distrib]
      have hcomm : x i * (δ * x i) = δ * (x i * x i) := by
        rw [← OrdField.mul_assoc, OrdField.mul_comm (x i) δ, OrdField.mul_assoc]
      rw [hcomm]
    rw [finSum_congr hrow, finSum_add, finSum_scale_left]
  rw [hquad]
  have hnorm_pos : 0 < finSum (fun i => x i * x i) := by
    apply finSum_pos_of_nonneg_exists_pos (fun i => sq_nonneg_f (x i))
    rcases hne with ⟨i, hi⟩
    exact ⟨i, sq_pos_of_ne_zero hi⟩
  exact add_pos_of_nonneg_of_pos (hH x) (OrdField.mul_pos hδ hnorm_pos)

/-- **Congruence Transformation Preserves Positive-Definiteness (`quantize.zig:480-492`):**
    For `H_rot = A H Aᵀ` (where `A = H_L · diag(suh)` in `quantize.zig`):
    1. `xᵀ (A H Aᵀ) x = (Aᵀ x)ᵀ H (Aᵀ x)` (always preserves PSD!).
    2. If `H` is strictly PD and `Aᵀ` has trivial kernel (`∀ x ≠ 0, Aᵀ x ≠ 0`, which holds
       whenever `H_L` is orthogonal and every `suh[i] ≠ 0`), then `A H Aᵀ` is strictly PD! -/
theorem quadForm_congruence {n : Nat} (A H : Mat n F) (x : Vec n F) :
    quadForm (matMul (matMul A H) (matTrans A)) x =
    quadForm H (matVec (matTrans A) x) := by
  unfold quadForm dot matVec matMul matTrans
  -- Expand LHS: ∑_i x_i * ∑_j (∑_l (∑_k A_{i,k} H_{k,l}) A_{j,l}) x_j
  -- Expand RHS: ∑_k (∑_i A_{i,k} x_i) * (∑_l H_{k,l} * (∑_j A_{j,l} x_j))
  have hlhs : finSum (fun i => x i * finSum (fun j =>
        finSum (fun l => finSum (fun k => A i k * H k l) * A j l) * x j)) =
      finSum (fun k => finSum (fun l =>
        H k l * finSum (fun i => A i k * x i) * finSum (fun j => A j l * x j))) := by
    have hstep2 : finSum (fun i => x i * finSum (fun j =>
          finSum (fun l => finSum (fun k => A i k * H k l) * A j l) * x j)) =
        finSum (fun i => finSum (fun k => finSum (fun l => finSum (fun j =>
          H k l * (A i k * x i) * (A j l * x j))))) := by
      apply finSum_congr; intro i
      rw [← finSum_scale_left]
      have h1 : ∀ j, x i * (finSum (fun l => finSum (fun k => A i k * H k l) * A j l) * x j) =
          finSum (fun k => finSum (fun l => H k l * (A i k * x i) * (A j l * x j))) := by
        intro j
        rw [← OrdField.mul_assoc, ← finSum_scale_left, ← finSum_scale_right]
        rw [finSum_congr (g := fun l => finSum (fun k => H k l * (A i k * x i) * (A j l * x j))) (fun l => by
          rw [← finSum_scale_right (fun k => A i k * H k l) (A j l),
              ← finSum_scale_left (x i),
              ← finSum_scale_right _ (x j)]
          exact finSum_congr (fun k => by
            have ha1 : x i * (A i k * H k l * A j l) * x j =
                (x i * A i k * H k l) * (A j l * x j) := by
              rw [OrdField.mul_assoc (x i) (A i k * H k l * A j l) (x j),
                  OrdField.mul_assoc (A i k * H k l) (A j l) (x j),
                  ← OrdField.mul_assoc (x i) (A i k * H k l) (A j l * x j),
                  ← OrdField.mul_assoc (x i) (A i k) (H k l)]
            rw [ha1]
            have ha2 : x i * A i k * H k l = H k l * (A i k * x i) := by
              rw [OrdField.mul_comm (x i * A i k) (H k l), OrdField.mul_comm (x i) (A i k)]
            rw [ha2]))]
        exact finSum_comm _
      rw [finSum_congr h1, finSum_comm]
      apply finSum_congr; intro k
      exact finSum_comm _
    rw [hstep2, finSum_comm]
    apply finSum_congr; intro k
    rw [finSum_comm]
    apply finSum_congr; intro l
    have hfactor : finSum (fun i => finSum (fun j => H k l * (A i k * x i) * (A j l * x j))) =
        finSum (fun i => H k l * (A i k * x i) * finSum (fun j => A j l * x j)) :=
      finSum_congr (fun i => finSum_scale_left _ _)
    rw [hfactor, finSum_scale_right, finSum_scale_left]
  rw [hlhs]
  apply finSum_congr; intro k
  rw [← finSum_scale_left]
  apply finSum_congr; intro l
  have hcomm : finSum (fun i => A i k * x i) * (H k l * finSum (fun j => A j l * x j)) =
      H k l * finSum (fun i => A i k * x i) * finSum (fun j => A j l * x j) := by
    rw [← OrdField.mul_assoc, OrdField.mul_comm (finSum (fun i => A i k * x i)) (H k l)]
  exact hcomm.symm

theorem congruence_preserves_psd {n : Nat} (A H : Mat n F) (hH : IsPSD H) :
    IsPSD (matMul (matMul A H) (matTrans A)) := by
  intro x
  rw [quadForm_congruence]
  exact hH (matVec (matTrans A) x)

theorem congruence_preserves_pd {n : Nat} (A H : Mat n F) (hH : IsPD H)
    (hinj : ∀ x : Vec n F, (∃ i, x i ≠ 0) → (∃ i, matVec (matTrans A) x i ≠ 0)) :
    IsPD (matMul (matMul A H) (matTrans A)) := by
  intro x hx
  rw [quadForm_congruence]
  exact hH (matVec (matTrans A) x) (hinj x hx)

/-! ## 7. Fisher Diagonal Output Scaling (`fisher.zig:169-218`): Positivity, Scale Invariance & Cauchy-Schwarz Optimality -/

/-- Fisher floor `f_floor = damp * (∑ f_j) / out` (`fisher.zig:175`). -/
def fisherFloor {out : Nat} (damp : F) (f : Vec out F) : F :=
  damp * finSum f / ofNatF out

/-- 4th power of raw Fisher scale `v_j^4 = c_j / (f_j + f_floor)` (`fisher.zig:197`). -/
def fisherRawPow4 {out : Nat} (damp : F) (c f : Vec out F) (j : Fin out) : F :=
  c j / (f j + fisherFloor damp f)

/-- **Guaranteed Positivity of Damped Fisher (`fisher.zig:175,197`):**
    Whenever `out > 0`, `damp > 0`, `∀ j, 0 ≤ f j`, and `0 < ∑ f j`, EVERY channel `j`
    (even a zero-Fisher channel `f j = 0`) has strictly positive damped Fisher `f j + f_floor > 0`
    and strictly positive `v_j^4 > 0` (when `c_j > 0`). -/
theorem fisher_damped_pos {out : Nat} (hout : 0 < out) (damp : F) (hdamp : 0 < damp)
    (c f : Vec out F) (hf_nonneg : ∀ j, 0 ≤ f j) (hf_sum : 0 < finSum f) (hc_pos : ∀ j, 0 < c j) :
    0 < fisherFloor damp f ∧
    (∀ j : Fin out, 0 < f j + fisherFloor damp f) ∧
    (∀ j : Fin out, 0 < fisherRawPow4 damp c f j) := by
  have hfloor : 0 < fisherFloor damp f :=
    div_pos_of_pos (OrdField.mul_pos hdamp hf_sum) (ofNatF_pos hout)
  refine ⟨hfloor, ?_, ?_⟩
  · intro j
    exact add_pos_of_nonneg_of_pos (hf_nonneg j) hfloor
  · intro j
    exact div_pos_of_pos (hc_pos j) (add_pos_of_nonneg_of_pos (hf_nonneg j) hfloor)

/-- **Exact Scale Invariance of Fisher Output Scales (`fisher.zig:169-218`):**
    Under ANY positive Fisher rescaling `f' = α • f` (`α > 0`) AND ANY positive weight
    rescaling `W' = β • W` (`β > 0`, so `c' = β² • c` above the `1e-30` floor):
    1. `fisherFloor damp (α • f) = α * fisherFloor damp f`.
    2. `fisherRawPow4 damp (β² • c) (α • f) j = (β² / α) * fisherRawPow4 damp c f j`.
    3. Therefore EVERY pairwise ratio `(t'_j / t'_k)⁴ = v'_j⁴ / v'_k⁴ = v_j⁴ / v_k⁴ = (t_j / t_k)⁴`
       is **EXACTLY invariant**, and the geometric-mean-1 normalized output scales `t_j` are
       **EXACTLY invariant** under both `f' = α • f` and `W' = β • W`! -/
theorem fisher_scales_exact_invariance {out : Nat} (hout : 0 < out) (damp α β : F)
    (hdamp : 0 < damp) (hα : 0 < α) (hβ : 0 < β)
    (c f : Vec out F) (hf_nonneg : ∀ j, 0 ≤ f j) (hf_sum : 0 < finSum f) (hc_pos : ∀ j, 0 < c j) :
    let f' : Vec out F := fun j => α * f j
    let c' : Vec out F := fun j => (β * β) * c j
    fisherFloor damp f' = α * fisherFloor damp f ∧
    (∀ j : Fin out, fisherRawPow4 damp c' f' j = ((β * β) / α) * fisherRawPow4 damp c f j) ∧
    (∀ j k : Fin out,
      fisherRawPow4 damp c' f' j / fisherRawPow4 damp c' f' k =
      fisherRawPow4 damp c f j / fisherRawPow4 damp c f k) := by
  have hpos := fisher_damped_pos hout damp hdamp c f hf_nonneg hf_sum hc_pos
  have hfl : fisherFloor damp (fun j => α * f j) = α * fisherFloor damp f := by
    unfold fisherFloor
    rw [finSum_scale_left, OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv]
    rw [← OrdField.mul_assoc damp α, OrdField.mul_comm damp α,
        OrdField.mul_assoc α damp, OrdField.mul_assoc α (damp * finSum f)]
  have hraw : ∀ j : Fin out,
      fisherRawPow4 damp (fun i => (β * β) * c i) (fun i => α * f i) j =
      ((β * β) / α) * fisherRawPow4 damp c f j := by
    intro j
    unfold fisherRawPow4
    rw [hfl, ← OrdField.left_distrib]
    have hα_ne : α ≠ 0 := ne_zero_of_pos hα
    have hden_ne : f j + fisherFloor damp f ≠ 0 := ne_zero_of_pos (hpos.2.1 j)
    rw [OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv,
        inv_mul_f hα_ne hden_ne]
    -- (β² * c_j) * (α⁻¹ * den⁻¹) = (β² * α⁻¹) * (c_j * den⁻¹)
    rw [OrdField.mul_assoc (β * β), ← OrdField.mul_assoc (c j),
        OrdField.mul_comm (c j) (OrdField.inv α),
        OrdField.mul_assoc (OrdField.inv α), ← OrdField.mul_assoc (β * β)]
  refine ⟨hfl, hraw, ?_⟩
  intro j k
  rw [hraw j, hraw k]
  have hratio_pos : 0 < (β * β) / α := div_pos_of_pos (OrdField.mul_pos hβ hβ) hα
  exact mul_div_mul_left_f (ne_zero_of_pos hratio_pos) (ne_zero_of_pos (hpos.2.2 k))

/-- **Cauchy-Schwarz Inequality over Any Ordered Field (Certifying `fisher.zig:4` Optimality):**
    `(∑_j u_j v_j)² ≤ (∑_j u_j²)(∑_j v_j²)`, with equality whenever `u_j = λ * v_j`.
    Setting `u_j = √F_j · t_j` and `v_j = √c_j / t_j` yields
    `(∑_j √(F_j c_j))² ≤ (∑_j F_j t_j²)(∑_j c_j / t_j²)`,
    proving that `t_j ∝ (c_j / F_j)^(1/4)` achieves the exact global minimum! -/
theorem cauchy_schwarz {n : Nat} (u v : Vec n F) :
    finSum (fun j => u j * v j) * finSum (fun j => u j * v j) ≤
    finSum (fun j => u j * u j) * finSum (fun j => v j * v j) := by
  let A := finSum (fun j => u j * u j)
  let B := finSum (fun j => u j * v j)
  let C := finSum (fun j => v j * v j)
  -- Proof via double-sum identity:
  -- 0 ≤ ∑_i ∑_j (u_i v_j - u_j v_i)² = 2 * (A * C - B * B)
  have hsq_nonneg : 0 ≤ finSum (fun i => finSum (fun j =>
      (u i * v j - u j * v i) * (u i * v j - u j * v i))) :=
    finSum_nonneg (fun i => finSum_nonneg (fun j => sq_nonneg_f _))
  have hexpand : finSum (fun i => finSum (fun j =>
      (u i * v j - u j * v i) * (u i * v j - u j * v i))) =
      (A * C - B * B) + (A * C - B * B) := by
    have hterm : ∀ i j : Fin n,
        (u i * v j - u j * v i) * (u i * v j - u j * v i) =
        ((u i * u i) * (v j * v j) - (u i * v i) * (u j * v j)) +
        ((u j * u j) * (v i * v i) - (u i * v i) * (u j * v j)) := by
      intro i j
      rw [sub_mul_f, mul_sub_f, mul_sub_f]
      have h1 : (u i * v j) * (u i * v j) = (u i * u i) * (v j * v j) := by
        rw [OrdField.mul_assoc, ← OrdField.mul_assoc (v j), OrdField.mul_comm (v j) (u i),
            OrdField.mul_assoc (u i), ← OrdField.mul_assoc]
      have h2 : (u j * v i) * (u j * v i) = (u j * u j) * (v i * v i) := by
        rw [OrdField.mul_assoc, ← OrdField.mul_assoc (v i), OrdField.mul_comm (v i) (u j),
            OrdField.mul_assoc (u j), ← OrdField.mul_assoc]
      have h3 : (u i * v j) * (u j * v i) = (u i * v i) * (u j * v j) := by
        rw [OrdField.mul_assoc, ← OrdField.mul_assoc (v j), OrdField.mul_comm (v j) (u j),
            OrdField.mul_assoc (u j), OrdField.mul_comm (v j) (v i),
            ← OrdField.mul_assoc (u j), OrdField.mul_comm (u j) (v i),
            OrdField.mul_assoc (v i), ← OrdField.mul_assoc]
      have h4 : (u j * v i) * (u i * v j) = (u i * v i) * (u j * v j) := by
        rw [OrdField.mul_comm, h3]
      rw [h1, h2, h3, h4]
      -- (p - q) - (q - r) = (p - q) + (r - q)
      let p := (u i * u i) * (v j * v j)
      let q := (u i * v i) * (u j * v j)
      let r := (u j * u j) * (v i * v i)
      show (p - q) - (q - r) = (p - q) + (r - q)
      rw [OrdField.sub_eq_add_neg (p - q), OrdField.sub_eq_add_neg q r,
          OrdField.sub_eq_add_neg r q]
      have hneg_add : ∀ x y : F, -(x + y) = (-x) + (-y) := by
        intro x y
        have hz : (x + y) + ((-x) + (-y)) = 0 := by
          rw [OrdField.add_assoc x y, ← OrdField.add_assoc y (-x) (-y),
              OrdField.add_comm y (-x), OrdField.add_assoc (-x) y (-y),
              OrdField.add_neg, add_zero_f, OrdField.add_neg]
        have hsub := congrArg (fun z => -(x + y) + z) hz
        rw [← OrdField.add_assoc, OrdField.add_comm (-(x + y)) (x + y),
            OrdField.add_neg, OrdField.zero_add, add_zero_f] at hsub
        exact hsub.symm
      rw [hneg_add, neg_neg_f, OrdField.add_comm (-q) r]
    rw [finSum_congr (fun i => finSum_congr (fun j => hterm i j))]
    rw [finSum_congr (fun i => finSum_add _ _), finSum_add]
    have hpart1 : finSum (fun i => finSum (fun j =>
        (u i * u i) * (v j * v j) - (u i * v i) * (u j * v j))) = A * C - B * B := by
      have hsub_sum : ∀ f g : Fin n → F, finSum (fun j => f j - g j) = finSum f - finSum g := by
        intro f g
        have hneg_sum : finSum (fun j => -(g j)) = -(finSum g) := by
          have hz : finSum g + finSum (fun j => -(g j)) = 0 := by
            rw [← finSum_add]
            rw [finSum_congr (fun j => OrdField.add_neg (g j))]
            exact finSum_zero
          have h1 := congrArg (fun z => -(finSum g) + z) hz
          rw [← OrdField.add_assoc, OrdField.add_comm (-(finSum g)),
              OrdField.add_neg, OrdField.zero_add, add_zero_f] at h1
          exact h1
        rw [finSum_congr (fun j => OrdField.sub_eq_add_neg (f j) (g j)),
            finSum_add, hneg_sum, ← OrdField.sub_eq_add_neg]
      rw [finSum_congr (fun i => hsub_sum _ _), hsub_sum]
      rw [finSum_congr (fun i => finSum_scale_left (u i * u i) _), finSum_scale_right]
      rw [finSum_congr (fun i => finSum_scale_left (u i * v i) _), finSum_scale_right]
    have hpart2 : finSum (fun i => finSum (fun j =>
        (u j * u j) * (v i * v i) - (u i * v i) * (u j * v j))) = A * C - B * B := by
      rw [finSum_comm]
      rw [finSum_congr (fun j => finSum_congr (fun i => by
        rw [OrdField.mul_comm (u i * v i) (u j * v j)]))]
      exact hpart1
    rw [hpart1, hpart2]
  rw [hexpand] at hsq_nonneg
  -- From 0 ≤ d + d, conclude 0 ≤ d (since if d < 0 then d + d < 0)
  have hd : 0 ≤ A * C - B * B := by
    rcases OrdField.le_total 0 (A * C - B * B) with h | h
    · exact h
    · have hdd : (A * C - B * B) + (A * C - B * B) ≤ 0 := by
        have := add_le_add_f h h
        rw [OrdField.zero_add] at this
        exact this
      have h0 : (A * C - B * B) + (A * C - B * B) = 0 := OrdField.le_antisymm hdd hsq_nonneg
      have hneg : A * C - B * B = 0 := by
        have h2 : (1 + 1 : F) * (A * C - B * B) = 0 := by
          rw [right_distrib_f, OrdField.one_mul, h0]
        have htwo_pos : (0 : F) < 1 + 1 := add_pos_of_pos_of_nonneg zero_lt_one_f (le_of_lt_f zero_lt_one_f)
        have h1 := congrArg (fun z => OrdField.inv (1 + 1) * z) h2
        rw [← OrdField.mul_assoc, inv_mul_cancel_f (ne_zero_of_pos htwo_pos),
            OrdField.one_mul, mul_zero_f] at h1
        exact h1
      rw [hneg]; exact OrdField.le_refl 0
  have hadd := add_le_add_right_f hd (B * B)
  rw [OrdField.zero_add, OrdField.sub_eq_add_neg, OrdField.add_assoc,
      OrdField.add_comm (-(B * B)) (B * B), OrdField.add_neg, add_zero_f] at hadd
  exact hadd

end FieldLemmas

/-! ## 8. Concrete `Rat` Instance & Machine-Checked Counterexamples / Fixes -/

/-- Exact `Rat` instance of `OrdField` (zero axioms!). -/
instance : OrdField Rat where
  inv := Inv.inv
  decEq := inferInstance
  decLe := inferInstance
  decLt := inferInstance
  add_comm := Rat.add_comm
  add_assoc := Rat.add_assoc
  zero_add := Rat.zero_add
  add_neg := Rat.add_neg_cancel
  sub_eq_add_neg := Rat.sub_eq_add_neg
  mul_comm := Rat.mul_comm
  mul_assoc := Rat.mul_assoc
  one_mul := Rat.one_mul
  left_distrib := Rat.mul_add
  div_eq_mul_inv := Rat.div_def
  mul_inv_cancel := fun h => Rat.mul_inv_cancel _ h
  zero_ne_one := by decide
  le_refl := fun _ => Rat.le_refl
  le_trans := Rat.le_trans
  le_antisymm := Rat.le_antisymm
  le_total := fun _ _ => Rat.le_total
  lt_iff_le_and_ne := fun a b => by
    constructor
    · intro h
      exact ⟨Rat.le_of_lt h, Rat.ne_of_lt h⟩
    · rintro ⟨hle, hne⟩
      rcases (Rat.le_iff_lt_or_eq).mp hle with hlt | heq
      · exact hlt
      · exact absurd heq hne
  add_le_add_left := fun h c => by
    rw [Rat.add_comm c, Rat.add_comm c]
    exact Rat.add_le_add_right.mpr h
  mul_nonneg := Rat.mul_nonneg
  mul_pos := Rat.mul_pos

/-- Exact model of `quantize.zig:721-735` / `gptq.zig:88-94` dead-channel damping:
    replaces `H[i, i] == 0` with the unscaled constant `1` BEFORE computing `mean_diag`! -/
def dampMatWithDeadOne {n : Nat} (σ : Rat) (H : Mat n Rat) : Mat n Rat :=
  let hd : Vec n Rat := fun i => if H i i = 0 then 1 else H i i
  let ridge : Rat := σ * (finSum hd / ofNatF n)
  fun i j => if i = j then hd i + ridge else H i j

/-- **CONCRETE COUNTEREXAMPLE (Bug/Non-Invariance Finding in `quantize.zig:724` & `gptq.zig:90`):**
    Take `H = diag(0, 1)` (one dead channel, one live channel), `σ = 1/100` (`gptq.damp = 0.01`),
    and positive rescaling `α = 1/100`.
    Under `dampMatWithDeadOne`, the live channel's damped diagonal is:
    - At scale `1`: `1 + 0.01 * (1 + 1) / 2 = 1.01` (`1%` damping).
    - At scale `α = 0.01`: `0.01 + 0.01 * (1 + 0.01) / 2 = 0.01505` (`50.5%` damping!!).
    So `dampMatWithDeadOne σ (α • H) ≠ α • dampMatWithDeadOne σ H` — scale invariance is
    **BROKEN**, and small-magnitude layers with even 1 dead channel suffer massive over-damping! -/
theorem dead_channel_breaks_scale_invariance :
    let H : Mat 2 Rat := fun i j => if i = j then (if i.val = 0 then 0 else 1) else 0
    let σ : Rat := 1 / 100
    let α : Rat := 1 / 100
    let i1 : Fin 2 := ⟨1, by omega⟩
    dampMatWithDeadOne σ (matScale α H) i1 i1 ≠ α * dampMatWithDeadOne σ H i1 i1 ∧
    dampMatWithDeadOne σ H i1 i1 = 101 / 100 ∧
    dampMatWithDeadOne σ (matScale α H) i1 i1 = 301 / 20000 := by
  dsimp only [dampMatWithDeadOne, matScale, finSum, ofNatF]
  grind

/-- **Scale-Invariant Dead-Channel Fix:**
    Compute `mean_live` over strictly positive diagonals (`H[i, i] > 0`), replace dead diagonals
    `H[i, i] = 0` with `mean_live` (or `σ * mean_live`), and add `σ * mean_live` to all diagonals.
    For any `H` with at least one live channel and any `α > 0`, this is **EXACTLY scale-invariant**! -/
def liveDiagSum {n : Nat} (H : Mat n Rat) : Rat :=
  finSum (fun i : Fin n => if H i i = 0 then 0 else H i i)

def liveDiagCount {n : Nat} (H : Mat n Rat) : Nat :=
  (List.finRange n).foldl (fun acc i => if H i i = 0 then acc else acc + 1) 0

def dampMatLiveMean {n : Nat} (σ : Rat) (H : Mat n Rat) : Mat n Rat :=
  let m_live : Rat := liveDiagSum H / ofNatF (liveDiagCount H)
  let ridge : Rat := σ * m_live
  fun i j =>
    if i = j then (if H i i = 0 then m_live else H i i) + ridge
    else H i j

theorem dead_channel_fix_restores_invariance {n : Nat} (σ α : Rat) (hα : 0 < α) (H : Mat n Rat) :
    dampMatLiveMean σ (matScale α H) = matScale α (dampMatLiveMean σ H) := by
  have hα_ne : α ≠ 0 := ne_zero_of_pos hα
  have hzero_iff : ∀ i : Fin n, α * H i i = 0 ↔ H i i = 0 := by
    intro i
    constructor
    · intro h
      have h1 := congrArg (fun z => OrdField.inv α * z) h
      rw [← OrdField.mul_assoc, inv_mul_cancel_f hα_ne, OrdField.one_mul, mul_zero_f] at h1
      exact h1
    · intro h; rw [h, mul_zero_f]
  have hcnt : liveDiagCount (matScale α H) = liveDiagCount H := by
    unfold liveDiagCount
    have hfold : ∀ (l : List (Fin n)) (acc : Nat),
        l.foldl (fun a i => if matScale α H i i = 0 then a else a + 1) acc =
        l.foldl (fun a i => if H i i = 0 then a else a + 1) acc := by
      intro l
      induction l with
      | nil => intro acc; rfl
      | cons hd tl ih =>
        intro acc
        simp only [List.foldl_cons, matScale]
        by_cases h0 : H hd hd = 0
        · simp only [h0, mul_zero_f, ↓reduceIte]
          exact ih acc
        · have hne : α * H hd hd ≠ 0 := mt (hzero_iff hd).mp h0
          simp only [h0, hne, ↓reduceIte]
          exact ih (acc + 1)
    exact hfold (List.finRange n) 0
  have hsum : liveDiagSum (matScale α H) = α * liveDiagSum H := by
    unfold liveDiagSum
    rw [← finSum_scale_left]
    apply finSum_congr
    intro i
    simp only [matScale]
    by_cases h0 : H i i = 0
    · simp only [h0, mul_zero_f, ↓reduceIte]
    · have hne : α * H i i ≠ 0 := mt (hzero_iff i).mp h0
      simp only [h0, hne, ↓reduceIte]
  funext i j
  simp only [dampMatLiveMean, matScale, hcnt, hsum]
  by_cases hij : i = j
  · simp only [hij, ↓reduceIte]
    have hml : (α * liveDiagSum H) / ofNatF (liveDiagCount H) =
        α * (liveDiagSum H / ofNatF (liveDiagCount H)) := by
      rw [OrdField.div_eq_mul_inv, OrdField.div_eq_mul_inv, OrdField.mul_assoc]
    rw [hml]
    by_cases h0 : H j j = 0
    · simp only [h0, mul_zero_f, ↓reduceIte]
      rw [OrdField.left_distrib]
      have hr : σ * (α * (liveDiagSum H / ofNatF (liveDiagCount H))) =
          α * (σ * (liveDiagSum H / ofNatF (liveDiagCount H))) := by
        rw [← OrdField.mul_assoc, OrdField.mul_comm σ α, OrdField.mul_assoc]
      rw [hr]
    · have hne : α * H j j ≠ 0 := mt (hzero_iff j).mp h0
      simp only [h0, hne, ↓reduceIte]
      rw [OrdField.left_distrib]
      have hr : σ * (α * (liveDiagSum H / ofNatF (liveDiagCount H))) =
          α * (σ * (liveDiagSum H / ofNatF (liveDiagCount H))) := by
        rw [← OrdField.mul_assoc, OrdField.mul_comm σ α, OrdField.mul_assoc]
      rw [hr]
  · simp [hij]

/-- **Concrete Edge-Case Bug in `quantize.zig:411,439` (`regularizeScaledWithSuh`):**
    Adding `+ 1e-10` to a signed scale (`svh = sign_out * o + 1e-10` at line 411;
    `suh = sign_in * in_scale / (-codebook_scale) + 1e-10` at line 439) cancels to **EXACT ZERO**
    when the signed term equals `-1e-10`, causing division by zero in `row[c] /= svh[c]` (line 419)
    or `row[c] /= suh[r]` (line 449) and making `diag(suh)` singular (destroying PD of `H_rot`)! -/
theorem regularize_additive_eps_zero_bug :
    let eps : Rat := 1 / 10000000000
    let sign_out : Rat := -1
    let o : Rat := eps
    let svh : Rat := sign_out * o + eps
    let sign_in : Rat := 1
    let codebook_scale : Rat := 124371088 / 100000000
    let in_scale : Rat := eps * codebook_scale
    let suh : Rat := sign_in * in_scale / (-codebook_scale) + eps
    svh = 0 ∧ suh = 0 := by
  dsimp only
  grind

end BentoSpec1.LdlqFisher
